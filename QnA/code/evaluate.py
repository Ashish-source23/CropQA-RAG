"""Shared scorer for the team (Member 2, Karan).

Scores a predictions CSV (question_id, answer) against final_answer in training_set_15000.csv.
Every number in the report must come from this file.

Two splits:
  --split test (default)  the frozen 1,496-row test split. Report numbers only.
  --split val             the 1,342-row validation slice carved from the TRAIN split, exactly as in the
                          Model A notebook. Use this to choose models, prompts and settings (never test).
                          When you score on val, train/index only on the other 12,162 train rows
                          (get_validation_split() returns both parts, using the Model A notebook's code).

Metrics
  ROUGE-L    rouge_score, rougeL, use_stemmer=True (same setting Model A used to pick the retriever)
  BLEU, chrF sacrebleu: corpus-level scores (main numbers) + sentence-level scores per question
  BERTScore  roberta-large, layer 17, idf off (bert_score defaults for English).
             Our answers are long (median 412 words; BERTScore's encoder takes 512 tokens), so long
             texts are NOT truncated: each text is cut into 510-token windows, every window is encoded,
             and the token embeddings are joined before the usual greedy matching. For texts that fit in
             one window this gives the same result as bert_score.score(). We report raw P/R/F1 and
             F1 rescaled with bert_score's published baseline.

Checks (any failure stops with an error)
  columns are exactly question_id, answer; exactly one row per question of the split
  (1,496 test / 1,342 val); every id present, no extra ids;
  no missing or duplicate question_id; no empty answers; training CSV checksum matches split_info.json.

Outputs
  reports/scores.csv                     one row of averages per model and split
                                         (re-scoring the same model on the same split replaces its row)
  reports/per_question/<name>_<split>.csv  one row per question (for error analysis)

Usage in Colab (run as a script, so the name does not clash with the Hugging Face `evaluate` library):
  !pip install -q rouge_score sacrebleu bert_score
  BASE = '/content/drive/MyDrive/QnA'
  !python "{BASE}/code/evaluate.py" --pred "{BASE}/preds/B_test.csv"
  !python "{BASE}/code/evaluate.py" --pred "{BASE}/preds/B_val.csv" --split val   # for choosing settings
  # options: --name B  --batch-size 16  --no-bertscore (quick check: prints scores, saves nothing)
  !python "{BASE}/code/evaluate.py" --self-test      # once: checks BERTScore against the official library

Run on a GPU for BERTScore (a few minutes on a T4; very slow on CPU).
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

DEFAULT_BASE = '/content/drive/MyDrive/QnA'
N_TEST = 1496
N_VAL = 1342            # validation slice of the train split (Model A notebook)
BERT_MODEL = 'roberta-large'
BERT_LAYER = 17          # bert_score's default layer for roberta-large
SEED = 42


# loading and checks
def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_data(base):
    data_path = f'{base}/training_set_15000.csv'
    info = json.load(open(f'{base}/splits/split_info.json'))
    expected = info['checksums']['training_set_15000.csv']
    if md5(data_path) != expected:
        raise ValueError(f'{data_path} is not the team copy (checksum differs from split_info.json). '
                         'Use the CSV in the shared QnA folder.')
    return pd.read_csv(data_path, dtype=str, keep_default_na=False)


def get_validation_split(base=DEFAULT_BASE):
    
    from sklearn.model_selection import StratifiedGroupKFold
    data = load_data(base)
    train_ids = pd.read_csv(f'{base}/splits/train_ids.csv', dtype={'question_id': str})
    train_df = data.merge(train_ids[['question_id', 'group']], on='question_id').reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    folds = list(sgkf.split(train_df, y=np.zeros(len(train_df)), groups=train_df['group']))
    fit_idx, val_idx = min(folds, key=lambda f: abs(len(f[1]) - round(0.10 * len(train_df))))
    fit_df = train_df.iloc[fit_idx].reset_index(drop=True)
    val_df = train_df.iloc[val_idx].reset_index(drop=True)
    assert set(fit_df['group']).isdisjoint(val_df['group'])
    if len(val_df) != N_VAL:
        import sklearn
        raise ValueError(f'validation slice has {len(val_df)} rows, expected {N_VAL} as in the Model A notebook. '
                         f'scikit-learn {sklearn.__version__} splits differently; Colab\'s 1.5/1.6 match. '
                         'Tell Karan.')
    return fit_df, val_df


def load_references(base, split='test'):
    """References in split order: DataFrame(question_id, question, final_answer)."""
    if split == 'val':
        return get_validation_split(base)[1][['question_id', 'question', 'final_answer']]
    data = load_data(base)
    test_ids = pd.read_csv(f'{base}/splits/test_ids.csv', dtype={'question_id': str})
    refs = test_ids[['question_id']].merge(data[['question_id', 'question', 'final_answer']],
                                           on='question_id', how='left')
    if len(refs) != N_TEST or refs['final_answer'].isna().any():
        raise ValueError('test split does not match the training CSV')
    return refs


def check_predictions(pred, refs):
    """Stop with an error if the predictions file is not exactly one answer per test question."""
    errors = []
    if list(pred.columns) != ['question_id', 'answer']:
        errors.append(f'columns must be exactly [question_id, answer], got {list(pred.columns)}')
    else:
        if len(pred) != len(refs):
            errors.append(f'expected {len(refs)} rows, got {len(pred)}')
        ids = pred['question_id'].str.strip()
        if (ids == '').any():
            errors.append(f'{(ids == "").sum()} rows have an empty question_id')
        dup = ids[ids.duplicated()].unique()
        if len(dup):
            errors.append(f'{len(dup)} duplicate question_id(s), e.g. {list(dup[:3])}')
        missing = sorted(set(refs['question_id']) - set(ids))
        if missing:
            errors.append(f'{len(missing)} question_id(s) of the split missing, e.g. {missing[:3]}')
        extra = sorted(set(ids) - set(refs['question_id']) - {''})
        if extra:
            errors.append(f'{len(extra)} question_id(s) not in this split, e.g. {extra[:3]}')
        empty = pred.loc[pred['answer'].str.strip() == '', 'question_id']
        if len(empty):
            errors.append(f'{len(empty)} empty answer(s), e.g. {list(empty[:3])}')
    if errors:
        raise ValueError('predictions file failed the checks:\n  - ' + '\n  - '.join(errors))


def load_predictions(path, refs):
    pred = pd.read_csv(path, dtype=str, keep_default_na=False)
    check_predictions(pred, refs)
    pred['question_id'] = pred['question_id'].str.strip()
    # put predictions in the same order as the references
    merged = refs.merge(pred, on='question_id', how='left', validate='one_to_one')
    return merged


# ROUGE-L, BLEU, chrF
def rouge_l(preds, refs):
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    out = [scorer.score(r, p)['rougeL'] for p, r in zip(preds, refs)]   # score(target, prediction)
    return (np.array([s.precision for s in out]), np.array([s.recall for s in out]),
            np.array([s.fmeasure for s in out]))


def bleu_chrf(preds, refs):
    import sacrebleu
    from sacrebleu.metrics import BLEU, CHRF
    corpus_bleu = sacrebleu.corpus_bleu(preds, [refs]).score
    corpus_chrf = sacrebleu.corpus_chrf(preds, [refs]).score
    sbleu, schrf = BLEU(effective_order=True), CHRF()
    sent_bleu = np.array([sbleu.sentence_score(p, [r]).score for p, r in zip(preds, refs)])
    sent_chrf = np.array([schrf.sentence_score(p, [r]).score for p, r in zip(preds, refs)])
    return corpus_bleu, corpus_chrf, sent_bleu, sent_chrf


# BERTScore without truncation
class ChunkedBERTScore:
    """BERTScore (idf off) where long texts are encoded in 510-token windows instead of being cut."""

    def __init__(self, model_type=BERT_MODEL, layer=BERT_LAYER, device=None, batch_size=16):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tok = AutoTokenizer.from_pretrained(model_type)
        self.model = AutoModel.from_pretrained(model_type).to(self.device).eval()
        self.layer = layer
        self.batch_size = batch_size
        self.window = self.tok.model_max_length - 2          # room for <s> and </s>
        self.model_type = model_type
        self.baseline_f = self._baseline_f(model_type, layer)

    @staticmethod
    def _baseline_f(model_type, layer):
        import bert_score
        path = os.path.join(os.path.dirname(bert_score.__file__), 'rescale_baseline', 'en', f'{model_type}.tsv')
        if not os.path.exists(path):
            return None
        b = pd.read_csv(path)
        return float(b.loc[b['LAYER'] == layer, 'F'].iloc[0])

    def _chunks(self, text):
        # same tokenization as bert_score.utils.sent_encode, but without truncation
        from bert_score.utils import GPT2Tokenizer, RobertaTokenizer
        kw = {'add_prefix_space': True} if isinstance(self.tok, (GPT2Tokenizer, RobertaTokenizer)) else {}
        ids = self.tok.encode(text.strip(), add_special_tokens=False, **kw)
        return [ids[i:i + self.window] for i in range(0, len(ids), self.window)] or [[]]

    def _embed(self, texts):

        torch = self.torch
        pieces = []                                           # (text index, chunk ids)
        for t, text in enumerate(texts):
            for c in self._chunks(text):
                pieces.append((t, c))
        order = sorted(range(len(pieces)), key=lambda i: -len(pieces[i][1]))   # length-sorted batches
        out = [None] * len(pieces)
        cls, sep, pad = self.tok.cls_token_id, self.tok.sep_token_id, self.tok.pad_token_id
        with torch.no_grad():
            for s in range(0, len(order), self.batch_size):
                batch = [pieces[i][1] for i in order[s:s + self.batch_size]]
                L = max(len(b) for b in batch) + 2
                ids = torch.full((len(batch), L), pad, dtype=torch.long)
                mask = torch.zeros((len(batch), L), dtype=torch.long)
                for j, b in enumerate(batch):
                    ids[j, :len(b) + 2] = torch.tensor([cls] + b + [sep])
                    mask[j, :len(b) + 2] = 1
                h = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                               output_hidden_states=True).hidden_states[self.layer]
                for j, i in enumerate(order[s:s + self.batch_size]):
                    e = h[j, :len(batch[j]) + 2].float().cpu()          # <s> tokens </s>, no padding
                    out[i] = e / e.norm(dim=-1, keepdim=True)
        words = [[] for _ in texts]
        targets = [[] for _ in texts]
        for (t, _), e in zip(pieces, out):
            words[t].append(e[1:-1])
            targets[t].append(e)
        return [(torch.cat(w, 0), torch.cat(g, 0)) for w, g in zip(words, targets)]

    def score(self, preds, refs, block=32, progress=True):
        P, R, F, NC = [], [], [], []
        for s in range(0, len(preds), block):
            c_emb = self._embed(preds[s:s + block])
            r_emb = self._embed(refs[s:s + block])
            for (c_w, c_all), (r_w, r_all) in zip(c_emb, r_emb):
                p = (c_w @ r_all.T).max(dim=1).values.mean().item()    # each candidate word's best match
                rr = (r_w @ c_all.T).max(dim=1).values.mean().item()   # each reference word's best match
                P.append(p); R.append(rr); F.append(2 * p * rr / (p + rr) if p + rr > 0 else 0.0)
            NC += [len(self._chunks(t)) for t in refs[s:s + block]]
            if progress:
                print(f'  BERTScore {min(s + block, len(preds))}/{len(preds)}', end='\r', flush=True)
        if progress:
            print()
        P, R, F = np.array(P), np.array(R), np.array(F)
        F_resc = (F - self.baseline_f) / (1 - self.baseline_f) if self.baseline_f is not None else None
        return P, R, F, F_resc, np.array(NC)


def self_test(base=DEFAULT_BASE, n=24, model_type=BERT_MODEL, layer=BERT_LAYER):
    """Check the chunked BERTScore against the official bert_score.score() on texts short enough
    for one window (they must agree), and show how much truncation changes scores on full answers."""
    import bert_score
    refs = load_references(base)
    preds = refs['final_answer'].tolist()[1:n + 1] + refs['final_answer'].tolist()[:1]   # mismatched pairs
    golds = refs['final_answer'].tolist()[:n + 1]
    short_p, short_g = [p[:900] for p in preds], [g[:900] for g in golds]
    bs = ChunkedBERTScore(model_type=model_type, layer=layer)
    assert all(len(bs._chunks(t)) == 1 for t in short_p + short_g)
    P, R, F, F_resc, _ = bs.score(short_p, short_g, progress=False)
    P0, R0, F0 = bert_score.score(short_p, short_g, model_type=model_type, num_layers=layer,
                                  batch_size=16, device=bs.device)
    diffs = [abs(P - P0.numpy()).max(), abs(R - R0.numpy()).max(), abs(F - F0.numpy()).max()]
    if F_resc is not None:
        _, _, F0r = bert_score.score(short_p, short_g, model_type=model_type, num_layers=layer, lang='en',
                                     rescale_with_baseline=True, batch_size=16, device=bs.device)
        diffs.append(abs(F_resc - F0r.numpy()).max())
    print('max |ours - bert_score| on one-window texts (P, R, F[, F_rescaled]):',
          '  '.join(f'{d:.1e}' for d in diffs))
    ok = max(diffs) < 1e-3
    _, _, Ff, _, nc = bs.score(preds, golds, progress=False)
    _, _, Ft = bert_score.score(preds, golds, model_type=model_type, num_layers=layer,
                                batch_size=16, device=bs.device)
    print(f'full answers ({nc.max()} windows max): mean F1 chunked {Ff.mean():.4f} vs truncated {Ft.numpy().mean():.4f}')
    print('SELF-TEST PASSED' if ok else 'SELF-TEST FAILED: tell Karan')
    return ok


# main
def evaluate_file(pred_path, base=DEFAULT_BASE, split='test', name=None, bertscore=True, batch_size=16,
                  save=True):
    import random
    assert split in ('test', 'val')
    random.seed(SEED); np.random.seed(SEED)
    stem = os.path.splitext(os.path.basename(pred_path))[0]
    name = name or (stem[:-len('_' + split)] if stem.endswith('_' + split) else stem)
    refs = load_references(base, split)
    df = load_predictions(pred_path, refs)
    preds, golds = df['answer'].tolist(), df['final_answer'].tolist()
    print(f'{name} [{split}]: {len(df)} answers passed the checks')

    per_q = pd.DataFrame({'question_id': df['question_id'],
                          'pred_words': [len(p.split()) for p in preds],
                          'ref_words': [len(r.split()) for r in golds]})
    per_q['rougeL_p'], per_q['rougeL_r'], per_q['rougeL_f'] = rouge_l(preds, golds)
    c_bleu, c_chrf, per_q['bleu'], per_q['chrf'] = bleu_chrf(preds, golds)

    row = {'model': name, 'split': split, 'pred_file': os.path.basename(pred_path), 'n': len(df),
           'rougeL_f': per_q['rougeL_f'].mean(), 'bleu': c_bleu, 'chrf': c_chrf,
           'bleu_sent_mean': per_q['bleu'].mean(), 'chrf_sent_mean': per_q['chrf'].mean()}

    if bertscore:
        import torch
        torch.manual_seed(SEED)
        bs = ChunkedBERTScore(batch_size=batch_size)
        print(f'  BERTScore on {bs.device} ({bs.model_type}, layer {bs.layer}, {bs.window}-token windows)')
        P, R, F, F_resc, nc = bs.score(preds, golds)
        per_q['bertscore_p'], per_q['bertscore_r'], per_q['bertscore_f'] = P, R, F
        if F_resc is not None:
            per_q['bertscore_f_rescaled'] = F_resc
        per_q['ref_windows'] = nc
        row.update({'bertscore_p': P.mean(), 'bertscore_r': R.mean(), 'bertscore_f': F.mean(),
                    'bertscore_f_rescaled': F_resc.mean() if F_resc is not None else np.nan,
                    'bertscore_model': f'{bs.model_type} L{bs.layer}, {bs.window}-token windows, no truncation'})

    row.update({'pred_md5': md5(pred_path), 'scored_at': dt.datetime.now().strftime('%Y-%m-%d %H:%M')})
    row = {k: (round(v, 4) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()}

    if save:
        os.makedirs(f'{base}/reports/per_question', exist_ok=True)
        per_q.round(4).to_csv(f'{base}/reports/per_question/{name}_{split}.csv', index=False)
        scores_path = f'{base}/reports/scores.csv'
        old = pd.read_csv(scores_path) if os.path.exists(scores_path) else pd.DataFrame()
        if len(old):
            same = (old['model'] == name) & (old['split'] == split)
            if same.any():
                print(f'  replacing the earlier row for {name} [{split}] in reports/scores.csv')
                old = old[~same]
        pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(scores_path, index=False)
        print(f'  saved reports/scores.csv and reports/per_question/{name}_{split}.csv')
    print(pd.Series(row).to_string())
    return row, per_q


def main(argv=None):
    ap = argparse.ArgumentParser(description='Score a test-split predictions CSV (question_id, answer).')
    ap.add_argument('--pred', help='predictions CSV, e.g. preds/B_test.csv')
    ap.add_argument('--self-test', action='store_true',
                    help='check our BERTScore against the official bert_score library (run once on a GPU)')
    ap.add_argument('--base', default=DEFAULT_BASE, help='QnA folder (default: Colab Drive path)')
    ap.add_argument('--split', choices=['test', 'val'], default='test',
                    help='test = frozen test split (report numbers); val = validation slice (choosing settings)')
    ap.add_argument('--name', help='model name for scores.csv (default: file name without _test/_val)')
    ap.add_argument('--no-bertscore', action='store_true',
                    help='skip BERTScore: quick check only, prints scores and saves nothing')
    ap.add_argument('--batch-size', type=int, default=16)
    a = ap.parse_args(argv)
    if a.self_test:
        sys.exit(0 if self_test(a.base) else 1)
    if not a.pred:
        ap.error('--pred is required')
    try:
        evaluate_file(a.pred, base=a.base, split=a.split, name=a.name, bertscore=not a.no_bertscore,
                      batch_size=a.batch_size, save=not a.no_bertscore)
    except ValueError as e:
        sys.exit(f'ERROR: {e}')


if __name__ == '__main__':
    main()
