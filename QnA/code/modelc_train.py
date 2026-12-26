"""Model C: QLoRA fine-tuning, question to answer, no retrieval (Member 3, Ashish).

  --run tune   trains on the 12,162 fit rows, to compare settings on the validation slice
  --run final  trains on all 13,504 train rows

Saves the LoRA adapter to checkpoints/C/<tag>/. Rerun the same command after a time-out: training continues
from the last checkpoint. Intermediate checkpoints are deleted once training finishes.
"""
import argparse
import glob
import json
import os
import shutil

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

import modelc_utils as U


class QA(torch.utils.data.Dataset):
    # the prompt is masked in labels, so the loss only covers answer tokens
    def __init__(self, df, tok):
        self.rows = []
        for q, a in zip(df['question'], df['final_answer']):
            p = tok(U.build_prompt(tok, q), add_special_tokens=False)['input_ids']
            ans = tok(a + tok.eos_token, add_special_tokens=False)['input_ids']
            self.rows.append({'input_ids': (p + ans)[:U.MAX_LEN], 'labels': ([-100] * len(p) + ans)[:U.MAX_LEN]})

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def make_collate(pad):
    def collate(batch):
        L = max(len(b['input_ids']) for b in batch)
        return {'input_ids': torch.tensor([b['input_ids'] + [pad] * (L - len(b['input_ids'])) for b in batch]),
                'labels': torch.tensor([b['labels'] + [-100] * (L - len(b['labels'])) for b in batch]),
                'attention_mask': torch.tensor([[1] * len(b['input_ids']) + [0] * (L - len(b['input_ids']))
                                                for b in batch])}
    return collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True, help='QnA folder')
    ap.add_argument('--run', choices=['tune', 'final'], required=True)
    ap.add_argument('--tag', required=True, help='subfolder of checkpoints/C, e.g. lr2e-4_ep1 or final')
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--base-model', default=U.BASE_MODEL)
    a = ap.parse_args()

    set_seed(U.SEED)
    out = f'{a.base}/checkpoints/C/{a.tag}'
    os.makedirs(out, exist_ok=True)
    train_df, _ = U.load_splits(a.base)
    fit = U.load_evaluate(a.base).get_validation_split(a.base)[0] if a.run == 'tune' else train_df

    tok = U.load_tokenizer(a.base_model)
    ds = QA(fit, tok)
    print(a.run, len(ds), 'examples ->', out)
    print('truncated at MAX_LEN:', sum(len(r['input_ids']) == U.MAX_LEN for r in ds.rows), flush=True)

    model = U.load_model(a.base_model, dtype=torch.bfloat16).train()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={'use_reentrant': False})
    # all attention and MLP layers: q/k/v/o and gate/up/down for Qwen, Llama, Granite and SmolLM2,
    # the fused qkv_proj and gate_up_proj for Phi-3.5. adapter_config.json records the names used.
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias='none',
                                             task_type='CAUSAL_LM', target_modules='all-linear'))
    model.print_trainable_parameters()

    args = TrainingArguments(output_dir=out, per_device_train_batch_size=a.batch_size,
                             gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr,
                             num_train_epochs=a.epochs, lr_scheduler_type='cosine', warmup_ratio=0.03,
                             bf16=True, tf32=True, optim='paged_adamw_8bit', group_by_length=True,
                             gradient_checkpointing=True,
                             gradient_checkpointing_kwargs={'use_reentrant': False},
                             logging_steps=25, save_steps=200, save_total_limit=2, seed=U.SEED,
                             remove_unused_columns=False, report_to='none')
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=make_collate(tok.pad_token_id))
    trainer.train(resume_from_checkpoint=get_last_checkpoint(out))
    trainer.save_model(out)      # adapter only, not a merged model
    for c in glob.glob(f'{out}/checkpoint-*'):
        shutil.rmtree(c)
    json.dump({'base_model': a.base_model, 'run': a.run, 'rows': len(fit), 'epochs': a.epochs, 'lr': a.lr,
               'batch_size': a.batch_size, 'grad_accum': a.grad_accum, 'max_len': U.MAX_LEN,
               'max_new': U.MAX_NEW, 'seed': U.SEED, 'system': U.SYSTEM},
              open(f'{out}/run_config.json', 'w'), indent=2)
    # what inference.ipynb loads on Colab: the adapter (not a merged model) plus run_config.json
    for f in ['adapter_config.json', 'adapter_model.safetensors', 'run_config.json']:
        assert os.path.exists(f'{out}/{f}'), f'{f} missing in {out}'
    for f in sorted(os.listdir(out)):
        print(f'  {f:32s} {os.path.getsize(f"{out}/{f}") / 1e6:8.1f} MB')
    print('saved', out)


if __name__ == '__main__':
    main()
