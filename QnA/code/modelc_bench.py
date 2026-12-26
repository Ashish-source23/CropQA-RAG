"""Generation speed check for Model C (Member 3, Ashish). Run on the cluster via slurm/04_bench.slurm.

Generates the same validation questions with the base model (no adapter) in both precisions that
modelc_utils.load_for_generation supports, at the batch size each would use, and reports the speed. The
faster one becomes GEN_PRECISION / GEN_BATCH in modelc_utils.py. Never uses the test split.
Writes reports/modelc_generation_bench.csv.
"""
import argparse
import gc
import os
import time

import pandas as pd
import torch

import modelc_utils as U

MODES = [('fp16', 16), ('4bit', 32)]      # precision, batch size that fits a 15 GB T4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True, help='QnA folder')
    ap.add_argument('--n', type=int, default=64, help='validation questions')
    a = ap.parse_args()

    QE = U.load_evaluate(a.base)
    _, val_df = QE.get_validation_split(a.base)
    sample = val_df.sample(a.n, random_state=U.SEED).reset_index(drop=True)
    tok = U.load_tokenizer(U.BASE_MODEL)
    print('GPU:', torch.cuda.get_device_name(0), '| model:', U.BASE_MODEL, flush=True)

    rows = []
    for precision, batch in MODES:
        print(f'===== {precision}, batch {batch}', flush=True)
        model = U.load_for_generation(U.BASE_MODEL, precision=precision)
        torch.cuda.reset_peak_memory_stats()
        out_path = f'{a.base}/reports/.bench_{precision}.csv'
        t0 = time.time()
        pred = U.generate_answers(model, tok, sample, out_path, batch_size=batch)
        secs = time.time() - t0
        os.remove(out_path)
        _, _, f = QE.rouge_l(pred['answer'].tolist(), sample['final_answer'].tolist())
        new_tokens = sum(len(tok(t, add_special_tokens=False)['input_ids']) for t in pred['answer'])
        rows.append({'precision': precision, 'batch': batch, 'n': a.n, 'gpu': torch.cuda.get_device_name(0),
                     'seconds': round(secs, 1), 'tok_per_sec': round(new_tokens / secs, 1),
                     'peak_vram_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2),
                     'projected_hours_2496': round(secs / a.n * 2496 / 3600, 2),
                     'rougeL_val_sample': round(float(f.mean()), 4)})
        print(rows[-1], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    res = pd.DataFrame(rows)
    res.to_csv(f'{a.base}/reports/modelc_generation_bench.csv', index=False)
    print(res.to_string(index=False))
    best = res.sort_values('seconds').iloc[0]
    print(f'\nfaster: {best.precision} at batch {best.batch}. modelc_utils.py uses '
          f'{U.GEN_PRECISION} at batch {U.GEN_BATCH}' +
          ('' if (best.precision, best.batch) == (U.GEN_PRECISION, U.GEN_BATCH)
           else f' -> change it to GEN_PRECISION = {best.precision!r}, GEN_BATCH = {best.batch}'))


if __name__ == '__main__':
    main()
