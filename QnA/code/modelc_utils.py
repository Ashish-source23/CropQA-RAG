"""Shared helpers for Model C (Member 3, Ashish): prompt, model loading and batched greedy generation.

Used by modelc_choice.py, modelc_train.py, modelc_generate.py and inference.ipynb, so all of them build the
same prompt and generate with the same settings. Change BASE_MODEL here after reports/model_choice.md is written.

Usage (Colab):
    import sys; sys.path.append('/content/drive/MyDrive/QnA/code')
    import modelc_utils as U
"""
import os
import time

import pandas as pd

SEED = 42
BASE_MODEL = 'HuggingFaceTB/SmolLM2-1.7B-Instruct'    # chosen in reports/model_choice.md
SYSTEM = 'You are an agricultural expert. Answer the farmer\'s question with a detailed, accurate answer.'
MAX_LEN = 2048            # training: prompt + answer tokens, longer answers are cut
MAX_NEW = 1500            # inference: new tokens per answer
# Model C is trained in 4-bit (QLoRA) but generates from an fp16 base with the LoRA merged in memory:
# 4-bit decoding made only ~95-106 tok/s on the A100 (jobs 1184-1186). The A100 run and inference.ipynb on a
# 15 GB Colab T4 must use the same precision and batch size (modelc_generate.py saves both in run_config.json),
# because they change greedy output slightly. fp16 at batch 16 needs ~3.4 GB weights + ~5 GB cache for SmolLM2.
# If code/modelc_bench.py shows 4-bit is faster, use '4bit' with batch 32 instead.
GEN_PRECISION = 'fp16'
GEN_BATCH = 16
FALLBACK = 'No answer generated.'   # evaluate.py rejects empty answers


def load_splits(base):
    """Frozen split -> (train_df, test_df), same as the shared snippet in the folder rules."""
    data = pd.read_csv(f'{base}/training_set_15000.csv', dtype=str, keep_default_na=False)
    train_ids = pd.read_csv(f'{base}/splits/train_ids.csv', dtype={'question_id': str})
    test_ids = pd.read_csv(f'{base}/splits/test_ids.csv', dtype={'question_id': str})
    train_df = data[data.question_id.isin(train_ids.question_id)].reset_index(drop=True)
    test_df = data[data.question_id.isin(test_ids.question_id)].reset_index(drop=True)
    assert len(train_df) == 13504 and len(test_df) == 1496
    return train_df, test_df


def load_evaluate(base):
    """code/evaluate.py under another name, so it cannot clash with the Hugging Face `evaluate` library."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('qna_evaluate', f'{base}/code/evaluate.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_prompt(tok, question):
    msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def load_tokenizer(base_model=BASE_MODEL):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base_model)
    tok.padding_side = 'left'                    # needed for batched generation
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(base_model=BASE_MODEL, adapter=None, dtype=None):
    """4-bit base model, optionally with a LoRA adapter on top.

    Generation stays on the default float16 so the A100 and a Colab T4 run the same arithmetic.
    Training on the A100 passes torch.bfloat16.
    """
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    dtype = dtype or torch.float16
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(base_model, quantization_config=bnb, device_map={'': 0},
                                                 torch_dtype=dtype)
    # we always decode greedily; drop the model's sampling defaults so they do not warn on every batch
    g = model.generation_config
    g.do_sample, g.temperature, g.top_p, g.top_k = False, None, None, None
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return model.eval()


def load_for_generation(base_model=BASE_MODEL, adapter=None, precision=GEN_PRECISION):
    """Model for generating answers: 'fp16' = full fp16 base with the LoRA merged in memory (nothing merged is
    saved), '4bit' = the training setup from load_model()."""
    if precision == '4bit':
        return load_model(base_model, adapter=adapter)
    assert precision == 'fp16', precision
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16, device_map={'': 0})
    g = model.generation_config
    g.do_sample, g.temperature, g.top_p, g.top_k = False, None, None, None
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval()


def generate_answers(model, tok, df, out_path, batch_size=GEN_BATCH, max_new_tokens=MAX_NEW,
                     repetition_penalty=1.0, save_every=5):
    """Greedy answers for df (columns question_id, question) -> CSV with question_id, answer.

    Batches are built from the prompts sorted by length (stable), so a re-run makes the same batches.
    Finished batches are saved to <out_path>.partial.csv; a rerun after a disconnect continues from there.
    """
    import torch
    from transformers import set_seed
    set_seed(SEED)
    part_path = out_path + '.partial.csv'
    done = {}
    if os.path.exists(part_path):
        p = pd.read_csv(part_path, dtype=str, keep_default_na=False)
        done = dict(zip(p['question_id'], p['answer']))
        print(f'resuming: {len(done)} answers already saved')

    prompts = [build_prompt(tok, q) for q in df['question']]
    ids = df['question_id'].tolist()
    lens = [len(tok(p, add_special_tokens=False)['input_ids']) for p in prompts]
    order = sorted(range(len(df)), key=lambda i: lens[i])          # sorted() is stable
    batches = [order[s:s + batch_size] for s in range(0, len(order), batch_size)]

    t0, n_new = time.time(), 0
    for bi, b in enumerate(batches):
        if all(ids[i] in done for i in b):
            continue
        enc = tok([prompts[i] for i in b], return_tensors='pt', padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 repetition_penalty=repetition_penalty, pad_token_id=tok.pad_token_id)
        gen = out[:, enc['input_ids'].shape[1]:]
        n_new += int((gen != tok.pad_token_id).sum())
        for i, g in zip(b, gen):
            text = tok.decode(g, skip_special_tokens=True).strip()
            done[ids[i]] = text or FALLBACK
        if (bi + 1) % save_every == 0 or bi == len(batches) - 1:
            pd.DataFrame({'question_id': list(done), 'answer': list(done.values())}).to_csv(part_path, index=False)
            el = time.time() - t0
            print(f'  batch {bi + 1}/{len(batches)}  {len(done)}/{len(df)} answers  {el / 60:.1f} min  '
                  f'{n_new / max(el, 1e-9):.0f} tok/s', flush=True)
    pred = pd.DataFrame({'question_id': ids, 'answer': [done[i] for i in ids]})
    pred.to_csv(out_path, index=False)
    if os.path.exists(part_path):
        os.remove(part_path)
    print(f'saved {out_path} ({len(pred)} answers)')
    return pred
