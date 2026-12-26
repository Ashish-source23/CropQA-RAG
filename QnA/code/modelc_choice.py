"""Base model comparison for Model C (Member 3, Ashish). Run on the cluster via slurm/01_choice.slurm.

Generates for a fixed sample of the validation slice, never the test split. ROUGE-L here is a sanity check,
not a report number. Writes reports/model_choice_measurements.csv, one row per model, saved after each model.

By default only candidates without a row in that file are run, so a resubmit after a time-out continues and
earlier measurements are kept. --models NAME ... reruns those models and replaces their rows.
"""
import argparse
import gc
import os
import time

import numpy as np
import pandas as pd
import torch

import modelc_utils as U

# Instruct models of 1.5B-3B (Phi-3.5 is 3.8B, an upper reference), all supported by the pinned
# transformers 4.46.3 and none gated, so they download without a Hugging Face login.
CANDIDATES = [
    'Qwen/Qwen2.5-1.5B-Instruct',
    'Qwen/Qwen2.5-3B-Instruct',
    'unsloth/Llama-3.2-3B-Instruct',          # Meta's Llama-3.2-3B-Instruct weights, ungated copy
    'ibm-granite/granite-3.1-2b-instruct',
    'HuggingFaceTB/SmolLM2-1.7B-Instruct',
    'microsoft/Phi-3.5-mini-instruct',
]
N_NEEDED = 2496          # 1,496 test + 1,000 unseen


def save_row(path, row):
    """Add row to the measurements CSV, replacing an earlier row for the same model."""
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    if len(old):
        old = old[old['model'] != row['model']]
    res = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    res.to_csv(path, index=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True, help='QnA folder')
    ap.add_argument('--n', type=int, default=200, help='validation questions per model')
    # keep 8 so speeds compare with the first runs (jobs 1184, 1185); Model C itself uses U.GEN_BATCH
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--models', nargs='+', help='(re)run only these; default: candidates not yet measured')
    a = ap.parse_args()

    out_csv = f'{a.base}/reports/model_choice_measurements.csv'
    measured = set(pd.read_csv(out_csv)['model']) if os.path.exists(out_csv) else set()
    models = a.models or [m for m in CANDIDATES if m not in measured]
    print('already measured:', sorted(measured) or 'none')
    print('running:', models or 'nothing', flush=True)

    QE = U.load_evaluate(a.base)
    train_df, _ = U.load_splits(a.base)
    _, val_df = QE.get_validation_split(a.base)
    sample = val_df.sample(a.n, random_state=U.SEED).reset_index(drop=True)
    print('GPU:', torch.cuda.get_device_name(0), flush=True)

    res = None
    for name in models:
        print('=====', name, flush=True)
        model = tok = None
        try:
            tok = U.load_tokenizer(name)
            model = U.load_model(name)
            torch.cuda.reset_peak_memory_stats()
            out_path = f'{a.base}/reports/.choice_{name.split("/")[1]}.csv'
            t0 = time.time()
            pred = U.generate_answers(model, tok, sample, out_path, batch_size=a.batch_size)
            secs = time.time() - t0
            os.remove(out_path)
            _, _, f = QE.rouge_l(pred['answer'].tolist(), sample['final_answer'].tolist())
            new_tokens = sum(len(tok(t, add_special_tokens=False)['input_ids']) for t in pred['answer'])

            # how many training rows fit in MAX_LEN (prompt + answer)
            lens = np.array([len(tok(U.build_prompt(tok, q) + t, add_special_tokens=False)['input_ids'])
                             for q, t in zip(train_df['question'], train_df['final_answer'])])
            row = {'model': name, 'n': a.n, 'gpu': torch.cuda.get_device_name(0),
                   'seconds': round(secs, 1), 'tok_per_sec': round(new_tokens / secs, 1),
                   'peak_vram_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2),
                   'projected_hours_2496': round(secs / a.n * N_NEEDED / 3600, 2),
                   'rougeL_val_sample': round(float(f.mean()), 4),
                   'answer_words_median': int(pred['answer'].str.split().str.len().median()),
                   'train_tokens_median': int(np.median(lens)),
                   'train_tokens_p90': int(np.percentile(lens, 90)),
                   'pct_train_over_MAX_LEN': round(100 * float((lens > U.MAX_LEN).mean()), 1)}
            print(row, flush=True)
            res = save_row(out_csv, row)
        except Exception as e:           # not downloaded, gated, or failed while generating
            print('  skipped:', str(e)[:300], flush=True)
        finally:
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()

    if res is None and os.path.exists(out_csv):
        res = pd.read_csv(out_csv)
    if res is not None:
        print(res.sort_values('rougeL_val_sample', ascending=False).to_string(index=False))


if __name__ == '__main__':
    main()
