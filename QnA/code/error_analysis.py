"""Error analysis for all models (Member 2, Karan).

Reads only files the team already has:
  reports/per_question/<model>_test.csv   (written by evaluate.py)
  preds/<model>_test.csv                  (the answers)
  preds/A_dense_test_matches.csv, preds/B_rag_test_matches.csv   (retrieved training questions)
Models whose per-question file exists are included automatically (C and D once they are scored).
CPU only, about a minute. Prints every number used in reports/error_analysis.md.

Usage (Colab):  !python "/content/drive/MyDrive/QnA/code/error_analysis.py"
          or:   python error_analysis.py --base path/to/QnA
"""
import argparse
import os
import re
from collections import Counter

import numpy as np
import pandas as pd

SEED = 42
ALL_MODELS = ['A_bm25', 'A_dense', 'B', 'B_rag', 'C', 'D']
NEG = r"\b(?:no|not|without|never|don't|doesn't|isn't|aren't|can't|cannot|lack|lacking|absence|nor|fail|fails|failing)\b"
TYPES = [  # first match wins
    ('pest / insect', r'\b(pest|insect|borer|aphid|jassid|whitefly|white fly|mite|thrips|caterpillar|worm|bug|fly|hopper|beetle|termite|weevil|larva)'),
    ('disease', r'\b(disease|blight|rot|wilt|mildew|rust|virus|viral|fungal|fungus|bacterial|spot|mosaic|curl|canker|smut|blast)'),
    ('nutrient / fertilizer', r'\b(nutrient|deficien|fertili[sz]|manure|urea|npk|nitrogen|phosph|potash|potassium|zinc|boron|dose|compost)'),
    ('weed', r'\b(weed|herbicide)'),
    ('variety / seed', r'\b(variet|hybrid|seed|cultivar)'),
    ('cultivation / practice', r'\b(cultivat|sow|plant|grow|harvest|irrigat|spacing|nursery|practice|yield|season)'),
]
STATES = ['andhra pradesh', 'arunachal', 'assam', 'bihar', 'chhattisgarh', 'goa', 'gujarat', 'haryana', 'himachal',
          'jharkhand', 'karnataka', 'kerala', 'madhya pradesh', 'maharashtra', 'manipur', 'meghalaya', 'mizoram',
          'nagaland', 'odisha', 'punjab', 'rajasthan', 'sikkim', 'tamil nadu', 'telangana', 'tripura',
          'uttar pradesh', 'uttarakhand', 'west bengal', 'jammu', 'kashmir', 'ladakh', 'delhi']


def words(t):
    return re.findall(r'\w+', t.lower())


def numbers(t):
    return set(re.findall(r'\d+(?:\.\d+)?', t))


def ngrams(t, n=8):
    w = words(t)
    return {' '.join(w[i:i + n]) for i in range(len(w) - n + 1)}


def boot_diff(a, b, n=2000):
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(SEED)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), (d > 0).mean()


def main(base):
    pq_dir = f'{base}/reports/per_question'
    models = [m for m in ALL_MODELS if os.path.exists(f'{pq_dir}/{m}_test.csv')]
    data = pd.read_csv(f'{base}/training_set_15000.csv', dtype=str, keep_default_na=False).set_index('question_id')
    pq = {m: pd.read_csv(f'{pq_dir}/{m}_test.csv', dtype={'question_id': str}).set_index('question_id')
          for m in models}
    ids = pq[models[0]].index
    pred = {m: pd.read_csv(f'{base}/preds/{m}_test.csv', dtype=str, keep_default_na=False)
            .set_index('question_id')['answer'].loc[ids] for m in models}
    Q, R = data.loc[ids, 'question'], data.loc[ids, 'final_answer']
    F = pd.DataFrame({m: pq[m]['rougeL_f'] for m in models})
    BS = pd.DataFrame({m: pq[m]['bertscore_f_rescaled'] for m in models})
    pd.set_option('display.width', 200); pd.set_option('display.max_columns', 20)
    print('models:', models, ' questions:', len(ids))

    print('\n## 1. Overall (means of per-question scores)')
    print(pd.DataFrame({m: {'rougeL_f': F[m].mean(), 'rougeL_p': pq[m]['rougeL_p'].mean(),
                            'rougeL_r': pq[m]['rougeL_r'].mean(), 'bertscore_f': pq[m]['bertscore_f'].mean(),
                            'bs_rescaled': BS[m].mean(), 'bs_p': pq[m]['bertscore_p'].mean(),
                            'bs_r': pq[m]['bertscore_r'].mean(), 'median_words': pq[m]['pred_words'].median()}
                        for m in models}).T.round(4))
    print('reference median words:', int(pq[models[0]]['ref_words'].median()))

    print('\n## 2. Paired differences (bootstrap 95% CI over questions, seed 42)')
    pairs = [(a, b) for a, b in [('B_rag', 'B'), ('A_dense', 'B_rag'), ('A_dense', 'A_bm25'), ('A_dense', 'B'),
                                 ('C', 'B'), ('C', 'A_dense'), ('D', 'B_rag'), ('D', 'C'), ('D', 'A_dense')]
             if a in models and b in models]
    for a, b in pairs:
        for name, df in [('ROUGE-L', F), ('BERTScore resc.', BS)]:
            d, lo, hi, w = boot_diff(df[a], df[b])
            print(f'  {a:7s} - {b:7s} {name:15s} {d:+.4f}  [{lo:+.4f}, {hi:+.4f}]  {a} better on {w:.1%}')
    print('best model per question (ROUGE-L):', F.idxmax(axis=1).value_counts().to_dict())

    print('\n## 3. By reference answer length (words)')
    rw = pq[models[0]]['ref_words']
    lb = pd.cut(rw, [0, 250, 412, 916, 10 ** 6], labels=['<250', '250-412', '412-916', '>916'])
    print('ROUGE-L'); print(F.groupby(lb, observed=True).mean().round(3).assign(n=lb.value_counts()))
    print('BERTScore rescaled'); print(BS.groupby(lb, observed=True).mean().round(3))

    print('\n## 4. By how similar the nearest training question is (A_dense top-1 cosine)')
    sim = pd.read_csv(f'{base}/preds/A_dense_test_matches.csv', dtype={'test_question_id': str}) \
        .set_index('test_question_id')['score'].loc[ids]
    sb = pd.qcut(sim, 4, labels=['Q1 (least similar)', 'Q2', 'Q3', 'Q4 (most similar)'])
    print('quartile edges:', sim.quantile([0, .25, .5, .75, 1]).round(3).tolist())
    print(F.groupby(sb, observed=True).mean().round(3))

    print('\n## 5. By question type (keyword rules, first match wins)')
    qt = Q.map(lambda q: next((t for t, rx in TYPES if re.search(rx, q.lower())), 'other'))
    print(F.groupby(qt).mean().round(3).assign(n=qt.value_counts()).sort_values('n', ascending=False))

    print('\n## 6. Negation in the question')
    neg = Q.str.contains(NEG, case=False, regex=True)
    print('negated questions:', int(neg.sum()))
    print(F.groupby(neg).mean().round(3).rename(index={False: 'no negation', True: 'negation'}))
    for m, f in [('A_dense', 'A_dense_test_matches.csv'), ('A_bm25', 'A_bm25_test_matches.csv')]:
        if m in models and os.path.exists(f'{base}/preds/{f}'):
            mt = pd.read_csv(f'{base}/preds/{f}', dtype=str, keep_default_na=False).set_index('test_question_id')
            lost = (~mt.loc[ids[neg], 'matched_train_question'].str.contains(NEG, case=False, regex=True))
            print(f'  {m}: negated test questions whose retrieved question has no negation word: '
                  f'{lost.sum()}/{neg.sum()} ({lost.mean():.0%})')
    mt = pd.read_csv(f'{base}/preds/A_dense_test_matches.csv', dtype=str).set_index('test_question_id')
    shown = set()
    for qid in ids[neg]:
        mq = mt.loc[qid, 'matched_train_question']
        if not re.search(NEG, mq, re.I) and Q[qid] not in shown and len(shown) < 8:
            shown.add(Q[qid])
            print(f'  {F.loc[qid, "A_dense"]:.3f}  "{Q[qid][:150]}"  ->  A_dense retrieved "{mq[:120]}"')

    print('\n## 7. Specific facts: numbers (doses, rates, days) in the answers')
    rn = R.map(numbers)
    for m in models:
        pn = pred[m].map(numbers)
        has = pn.map(len) > 0
        prec = pd.Series([len(p & r) / len(p) for p, r in zip(pn, rn) if p])
        print(f'  {m:7s} answers with numbers {has.mean():.0%}, numbers per answer {pn.map(len).mean():.1f}, '
              f'share of its numbers also in the reference {prec.mean():.0%}')
    print(f'  reference: answers with numbers {(rn.map(len) > 0).mean():.0%}, numbers per answer {rn.map(len).mean():.1f}')

    if 'B_rag' in models and os.path.exists(f'{base}/preds/B_rag_test_matches.csv'):
        print('\n## 8. B_rag: how much it copies from the retrieved examples')
        bm = pd.read_csv(f'{base}/preds/B_rag_test_matches.csv', dtype=str, keep_default_na=False)
        ex_ans = bm.groupby('test_question_id')['matched_train_id'].apply(
            lambda s: ' \n '.join(data.loc[s, 'final_answer'])).loc[ids]
        cp, nb_ex, nb_wrong = [], [], []
        for a, e, r in zip(pred['B_rag'], ex_ans, R):
            g = ngrams(a)
            cp.append(len(g & ngrams(e)) / len(g) if g else 0)
            pnum, enum, rnum = numbers(a), numbers(e), numbers(r)
            if pnum:
                nb_ex.append(len(pnum & enum) / len(pnum))
                nb_wrong.append(len((pnum & enum) - rnum) / len(pnum))
        cp = pd.Series(cp, index=ids)
        print(f'  8-word phrases of the answer found in the 3 examples: mean {cp.mean():.0%}, '
              f'answers with >50% copied {(cp > .5).mean():.0%}')
        print(f'  numbers in the answer that come from the examples: {np.mean(nb_ex):.0%}; '
              f'from the examples but NOT in the reference: {np.mean(nb_wrong):.0%}')
        cb = pd.cut(cp, [-.01, .1, .3, .5, 1.01], labels=['<10%', '10-30%', '30-50%', '>50%'])
        print('  B_rag ROUGE-L by how much it copied:'); print(F['B_rag'].groupby(cb, observed=True).agg(['mean', 'size']).round(3))
        top = bm[bm['rank'].astype(int) == 1].set_index('test_question_id').loc[ids]
        same_q = top['matched_train_question'].str.lower().str.strip() == Q.str.lower().str.strip()
        print(f'  test questions whose top example has the identical question text: {same_q.sum()}')

    print('\n## 9. Place names: answer mentions the state named in the question')
    st = Q.str.lower().map(lambda q: next((s for s in STATES if s in q), None))
    has_st = st.notna()
    print(f'  questions naming a state: {has_st.sum()} ({has_st.mean():.0%})')
    for m in models + ['reference']:
        txt = R if m == 'reference' else pred[m]
        hit = pd.Series([s in t.lower() for s, t in zip(st[has_st], txt[has_st])])
        print(f'  {m:9s} mentions it: {hit.mean():.0%}')

    print('\n## 10. Broken outputs (compared with the human-written references)')
    def uniq(t, n=8):          # share of distinct 8-word phrases; low = the text repeats itself
        w = words(t); g = [' '.join(w[k:k + n]) for k in range(len(w) - n + 1)]
        return len(set(g)) / len(g) if g else 1.0
    for m in models + ['reference']:
        a = R if m == 'reference' else pred[m]
        u = a.map(uniq)
        dots = a.str.rstrip().str.endswith('...')
        print(f'  {m:9s} empty/fallback {(a == "No answer generated.").sum():3d} | repeats itself (<70% distinct '
              f'8-word phrases) {(u < .7).sum():3d} | ends with "..." {dots.sum():3d} | over 1,000 words '
              f'{(a.map(lambda t: len(t.split())) > 1000).sum():3d}')
    if 'A_dense' in models:
        print(f'  A_dense ROUGE-L >= 0.9 (training set has the same answer under a different question): '
              f'{(F["A_dense"] >= .9).sum()}')

    print('\n## 11. Worst and best questions for B_rag vs A_dense (ROUGE-L)' if 'B_rag' in models else '')
    if 'B_rag' in models:
        d = (F['B_rag'] - F['A_dense']).sort_values()
        for qid in list(d.index[:3]) + list(d.index[-3:]):
            print(f'  {d[qid]:+.3f}  A_dense {F.loc[qid, "A_dense"]:.3f}  B_rag {F.loc[qid, "B_rag"]:.3f}  {Q[qid][:100]}')
    potash = Q[Q.str.contains('potash', case=False) & Q.str.contains('deficien', case=False)]
    if 'B_rag' in models and len(potash):
        qid = potash.index[0]
        a = pred['B_rag'][qid]
        print(f'\n  potash example {qid}: "Urea" in B_rag answer: {"urea" in a.lower()}, in reference: '
              f'{"urea" in R[qid].lower()}; B_rag ROUGE-L {F.loc[qid, "B_rag"]:.3f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='/content/drive/MyDrive/QnA')
    main(ap.parse_args().base)
