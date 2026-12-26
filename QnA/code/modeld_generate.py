"""Model D predictions from a saved adapter (Member 4, Prasanta).

  --sets val           preds/D_<tag>_rep<r>_val.csv (1,342 validation questions; needs a --run tune adapter,
                       examples retrieved from the 12,162 fit rows)
  --sets test unseen   preds/D_test.csv, preds/D_unseen.csv (needs the --run final adapter, examples
                       retrieved from the 13,504 train rows). Only after every setting is fixed.

k, the retrieved-answer length and the prompt come from run_config.json, so they match training.
What was retrieved for each question is saved to reports/D_retrieved_<set>.csv.
A finished output file is skipped; rerun the same command after a time-out to continue from .partial.csv.
"""
import argparse
import json
import os

import pandas as pd

import modelc_utils as U
import modeld_utils as D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True, help='QnA folder')
    ap.add_argument('--tag', required=True, help='subfolder of checkpoints/D')
    ap.add_argument('--sets', nargs='+', choices=['val', 'test', 'unseen'], required=True)
    ap.add_argument('--repetition-penalty', type=float, default=1.1)
    # keep the default: batch size changes greedy output slightly, and inference.ipynb reuses this value
    ap.add_argument('--batch-size', type=int, default=D.GEN_BATCH)
    ap.add_argument('--limit', type=int, help='smoke test: only the first N questions, written to tmp/')
    a = ap.parse_args()

    adapter = f'{a.base}/checkpoints/D/{a.tag}'
    cfg_path = f'{adapter}/run_config.json'
    cfg = json.load(open(cfg_path))
    if 'val' in a.sets:
        assert cfg['run'] == 'tune', 'validation answers need a --run tune adapter (trained on the fit rows)'
    if {'test', 'unseen'} & set(a.sets):
        assert cfg['run'] == 'final', 'test/unseen answers need the --run final adapter'

    train_df, test_df = U.load_splits(a.base)
    fit_df, val_df = U.load_evaluate(a.base).get_validation_split(a.base) if 'val' in a.sets else (None, None)
    index = fit_df if cfg['run'] == 'tune' else train_df
    assert len(index) == cfg['index_rows']

    jobs = []
    for s in a.sets:
        if s == 'val':
            df, out = val_df, f'{a.base}/preds/D_{a.tag}_rep{a.repetition_penalty}_val.csv'
        elif s == 'test':
            df, out = test_df, f'{a.base}/preds/D_test.csv'
        else:
            df = pd.read_csv(f'{a.base}/unseen_set_1000.csv', dtype=str, keep_default_na=False)
            assert len(df) == 1000
            out = f'{a.base}/preds/D_unseen.csv'
        if a.limit:
            df = df.head(a.limit)
            os.makedirs(f'{a.base}/tmp', exist_ok=True)
            out = f'{a.base}/tmp/{os.path.basename(out)}'
        if os.path.exists(out):
            print('exists, skipped:', out)
            continue
        jobs.append((s, df.reset_index(drop=True), out))
    if not jobs:
        return

    tok = U.load_tokenizer(cfg['base_model'])
    retriever = D.load_retriever(a.base, index)
    prompts = {}
    for s, df, out in jobs:
        prompts[s], log = D.build_prompts(tok, retriever, df, k=cfg['k'], ex_tokens=cfg['ex_tokens'])
        if not a.limit:
            os.makedirs(f'{a.base}/reports', exist_ok=True)
            log.to_csv(f'{a.base}/reports/D_retrieved_{s if s != "val" else a.tag + "_val"}.csv', index=False)
    del retriever

    model = U.load_for_generation(cfg['base_model'], adapter=adapter)
    print('generation:', U.GEN_PRECISION, 'batch', a.batch_size, 'rep', a.repetition_penalty, flush=True)
    for s, df, out in jobs:
        D.generate_answers(model, tok, df['question_id'].tolist(), prompts[s], out, batch_size=a.batch_size,
                           max_new_tokens=cfg['max_new'], repetition_penalty=a.repetition_penalty)

    if ({'test', 'unseen'} & set(a.sets)) and not a.limit:  # inference.ipynb reads these settings
        cfg.update({'repetition_penalty': a.repetition_penalty, 'gen_batch_size': a.batch_size,
                    'gen_precision': U.GEN_PRECISION})
        json.dump(cfg, open(cfg_path, 'w'), indent=2)


if __name__ == '__main__':
    main()
