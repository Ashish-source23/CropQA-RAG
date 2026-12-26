"""Model D: QLoRA fine-tuning of SmolLM2 with retrieved Q&A pairs in the prompt (Member 4, Prasanta).

Same base model, LoRA and optimiser settings as Model C (modelc_train.py); only the prompt differs.

  --run tune    trains on the 12,162 fit rows; examples are retrieved from the fit rows only
  --run final   trains on all 13,504 train rows; examples are retrieved from the train rows
  --dry-run     builds the prompts, prints their lengths and one example, and stops (no GPU training)

For each training question, every row of its own group is excluded from retrieval (see modeld_utils.retrieve).
Saves the LoRA adapter + run_config.json to checkpoints/D/<tag>/. Rerun the same command after a time-out:
training continues from the last checkpoint. If run_config.json already exists, training is skipped.
"""
import argparse
import gc
import glob
import json
import os
import shutil

import numpy as np
import torch

import modelc_utils as U
import modeld_utils as D


class QA(torch.utils.data.Dataset):
    # the prompt is masked in labels, so the loss only covers answer tokens.
    # The prompt is never cut; a long target answer is cut so prompt + answer fit max_len.
    def __init__(self, prompts, answers, tok, max_len):
        self.rows, self.cut = [], 0
        for p_text, a in zip(prompts, answers):
            p = tok(p_text, add_special_tokens=False)['input_ids']
            ans = tok(a + tok.eos_token, add_special_tokens=False)['input_ids']
            room = max_len - len(p)
            assert room >= 256, f'a prompt of {len(p)} tokens leaves no room for the answer: lower --k/--ex-tokens'
            if len(ans) > room:
                self.cut += 1
                ans = ans[:room]
            self.rows.append({'input_ids': p + ans, 'labels': [-100] * len(p) + ans})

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
    ap.add_argument('--tag', required=True, help='subfolder of checkpoints/D, e.g. tune_k2_ex384 or final')
    ap.add_argument('--k', type=int, default=D.K)
    ap.add_argument('--ex-tokens', type=int, default=D.EX_TOKENS)
    ap.add_argument('--max-len', type=int, default=D.MAX_LEN)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    from transformers import Trainer, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    set_seed(D.SEED)
    out = f'{a.base}/checkpoints/D/{a.tag}'
    if os.path.exists(f'{out}/run_config.json') and not a.dry_run:
        print('already trained:', out)
        return

    train_df, _ = U.load_splits(a.base)
    fit = U.load_evaluate(a.base).get_validation_split(a.base)[0] if a.run == 'tune' else train_df
    tok = U.load_tokenizer(D.BASE_MODEL)

    # prompts: retrieve from the training rows themselves, without the query's own group
    retriever = D.load_retriever(a.base, fit)
    prompts, log = D.build_prompts(tok, retriever, fit, k=a.k, ex_tokens=a.ex_tokens, groups=D.load_groups(a.base))
    del retriever
    gc.collect(); torch.cuda.empty_cache()
    same = (log['question_id'] == log['retrieved_id']).sum()
    assert same == 0, f'{same} prompts retrieved their own question'

    ds = QA(prompts, fit['final_answer'].tolist(), tok, a.max_len)
    plen = np.array([sum(1 for x in r['labels'] if x == -100) for r in ds.rows])
    tlen = np.array([len(r['input_ids']) for r in ds.rows])
    print(a.run, len(ds), 'examples ->', out)
    print(f'prompt tokens: median {np.median(plen):.0f}, p90 {np.percentile(plen, 90):.0f}, max {plen.max()}')
    print(f'total tokens:  median {np.median(tlen):.0f}, p90 {np.percentile(tlen, 90):.0f}, max {tlen.max()}')
    print(f'target answer cut to fit max_len {a.max_len}: {ds.cut} rows ({ds.cut / len(ds):.1%})')
    print(f'retrieval score of rank 1: median {log[log["rank"] == 1]["score"].median():.3f}')
    print('=' * 80, '\nEXAMPLE PROMPT\n', prompts[0], '\n', '=' * 80, flush=True)
    if a.dry_run:
        return

    os.makedirs(out, exist_ok=True)
    log.to_csv(f'{out}/train_retrieved.csv', index=False)

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    model = U.load_model(D.BASE_MODEL, dtype=torch.bfloat16).train()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={'use_reentrant': False})
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias='none',
                                             task_type='CAUSAL_LM', target_modules='all-linear'))
    model.print_trainable_parameters()

    args = TrainingArguments(output_dir=out, per_device_train_batch_size=a.batch_size,
                             gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr,
                             num_train_epochs=a.epochs, lr_scheduler_type='cosine', warmup_ratio=0.03,
                             bf16=True, tf32=True, optim='paged_adamw_8bit', group_by_length=True,
                             gradient_checkpointing=True,
                             gradient_checkpointing_kwargs={'use_reentrant': False},
                             logging_steps=25, save_steps=200, save_total_limit=2, seed=D.SEED,
                             remove_unused_columns=False, report_to='none')
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=make_collate(tok.pad_token_id))
    trainer.train(resume_from_checkpoint=get_last_checkpoint(out))
    trainer.save_model(out)  # adapter only, not a merged model
    for c in glob.glob(f'{out}/checkpoint-*'):
        shutil.rmtree(c)
    choice = json.load(open(f'{a.base}/code/retriever_choice.json'))
    json.dump({'model': 'D', 'base_model': D.BASE_MODEL, 'run': a.run, 'rows': len(fit), 'epochs': a.epochs,
               'lr': a.lr, 'batch_size': a.batch_size, 'grad_accum': a.grad_accum, 'max_len': a.max_len,
               'max_new': D.MAX_NEW, 'seed': D.SEED, 'system': D.SYSTEM,
               'k': a.k, 'ex_tokens': a.ex_tokens, 'retriever': choice['dense_model'],
               'index_rows': len(fit), 'train_exclude': 'own group', 'answers_cut': ds.cut},
              open(f'{out}/run_config.json', 'w'), indent=2)
    for f in ['adapter_config.json', 'adapter_model.safetensors', 'run_config.json']:
        assert os.path.exists(f'{out}/{f}'), f'{f} missing in {out}'
    for f in sorted(os.listdir(out)):
        print(f'  {f:32s} {os.path.getsize(f"{out}/{f}") / 1e6:8.1f} MB')
    print('saved', out)


if __name__ == '__main__':
    main()
