"""Model C predictions from a saved adapter (Member 3, Ashish).

  --sets val         preds/C_<tag>_val.csv, for choosing settings (all 1,342 validation questions)
  --sets test unseen preds/C_test.csv and preds/C_unseen.csv, only after settings are fixed

Rerun the same command after a time-out: generation continues from its .partial.csv.
"""
import argparse
import json

import pandas as pd

import modelc_utils as U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True, help='QnA folder')
    ap.add_argument('--tag', required=True, help='subfolder of checkpoints/C')
    ap.add_argument('--sets', nargs='+', choices=['val', 'test', 'unseen'], required=True)
    ap.add_argument('--repetition-penalty', type=float, default=1.0)
    # keep the default: batches change greedy output slightly, and inference.ipynb reuses this value
    ap.add_argument('--batch-size', type=int, default=U.GEN_BATCH)
    a = ap.parse_args()

    adapter = f'{a.base}/checkpoints/C/{a.tag}'
    cfg_path = f'{adapter}/run_config.json'
    cfg = json.load(open(cfg_path))
    tok = U.load_tokenizer(cfg['base_model'])
    model = U.load_for_generation(cfg['base_model'], adapter=adapter)
    print('generation:', U.GEN_PRECISION, 'batch', a.batch_size, flush=True)

    train_df, test_df = U.load_splits(a.base)
    for s in a.sets:
        if s == 'val':
            df = U.load_evaluate(a.base).get_validation_split(a.base)[1]
            rep = f'_rep{a.repetition_penalty}' if a.repetition_penalty != 1.0 else ''
            out = f'{a.base}/preds/C_{a.tag}{rep}_val.csv'
        elif s == 'test':
            df, out = test_df, f'{a.base}/preds/C_test.csv'
        else:
            df = pd.read_csv(f'{a.base}/unseen_set_1000.csv', dtype=str, keep_default_na=False)
            assert len(df) == 1000
            out = f'{a.base}/preds/C_unseen.csv'
        U.generate_answers(model, tok, df, out, batch_size=a.batch_size,
                           repetition_penalty=a.repetition_penalty)

    if 'test' in a.sets or 'unseen' in a.sets:     # inference.ipynb reads these settings
        cfg.update({'repetition_penalty': a.repetition_penalty, 'gen_batch_size': a.batch_size,
                    'gen_precision': U.GEN_PRECISION})
        json.dump(cfg, open(cfg_path, 'w'), indent=2)


if __name__ == '__main__':
    main()
