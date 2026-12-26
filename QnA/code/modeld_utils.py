"""Shared helpers for Model D (Member 4): fine-tuned SmolLM2 with retrieved Q&A pairs in the prompt.

Used by modeld_train.py, modeld_generate.py and the Model D cells of inference.ipynb, so the
retriever, the prompt and the generation settings are identical everywhere.
Built on modelc_utils.py: same base model, seed, tokenizer, model loading and fp16 generation as Model C.

Usage (Colab or cluster):
    import sys; sys.path.append(f'{BASE}/code')
    import modelc_utils as U, modeld_utils as D
"""
import json
import os
import sys
import time

import pandas as pd

import modelc_utils as U

SEED = U.SEED
BASE_MODEL = U.BASE_MODEL
SYSTEM = ("You are an agricultural expert. Answer the farmer's question with a detailed, accurate answer. "
          "Answers to similar earlier questions are given for reference; use them only where they apply.")
K = 2              # retrieved Q&A pairs per prompt (default; the value used is stored in run_config.json)
EX_TOKENS = 384    # each retrieved answer is cut to this many tokens
MAX_LEN = 3072     # training: prompt + answer tokens. The prompt is never cut; only the target answer is
MAX_NEW = U.MAX_NEW  # 1,500 new tokens, same as Model C
GEN_BATCH = 8      # longer prompts than C: batch 8 fits a 15 GB T4 (member3_handover.md, section 8)
FALLBACK = U.FALLBACK


def load_groups(base):
    """question_id -> group for the 13,504 train rows (splits/train_ids.csv)."""
    g = pd.read_csv(f'{base}/splits/train_ids.csv', dtype=str, keep_default_na=False)
    return dict(zip(g['question_id'], g['group']))


def load_retriever(base, index_df):
    """The shared dense retriever (locked choice in retriever_choice.json), indexed on index_df only."""
    if f'{base}/code' not in sys.path:
        sys.path.append(f'{base}/code')
    from retriever import Retriever
    choice = json.load(open(f'{base}/code/retriever_choice.json'))
    return Retriever(method='dense', model_name=choice['dense_model']).fit(index_df)


def retrieve(retriever, df, k=K, groups=None):
    """Top-k indexed rows for each row of df -> list (one per row) of [(question_id, question, answer, score)].

    groups (question_id -> group) is passed only when df is itself part of the index (training prompts).
    Then every indexed row of the query's own group is excluded, not only the query itself: the test split
    and the validation slice share no group with the rows they retrieve from, so training prompts must not
    contain same-group near-duplicates either, or the model learns to copy matches it never gets at test time.
    """
    exclude = None
    if groups is not None:
        members = {}
        for qid in retriever.df['question_id']:
            members.setdefault(groups[qid], []).append(qid)
        exclude = [members.get(groups.get(q), [q]) for q in df['question_id']]
    hits = retriever.search(df['question'].tolist(), k=k, exclude_ids=exclude)
    out = [[] for _ in range(len(df))]
    for r in hits.itertuples(index=False):
        out[r.query_idx].append((r.question_id, r.question, r.final_answer, r.score))
    return out


def _cut(tok, text, n):
    ids = tok(text, add_special_tokens=False)['input_ids']
    return text if len(ids) <= n else tok.decode(ids[:n]).rstrip() + ' ...'


def build_prompt(tok, question, examples, ex_tokens=EX_TOKENS):
    """ChatML prompt: system message, then the retrieved pairs, then the question."""
    parts = ['Answers to similar questions:']
    for i, (_, q, a, _) in enumerate(examples, 1):
        parts.append(f'Example {i}\nQuestion: {q}\nAnswer: {_cut(tok, a, ex_tokens)}')
    parts.append(f'Now answer this question:\n{question}')
    msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': '\n\n'.join(parts)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def build_prompts(tok, retriever, df, k=K, ex_tokens=EX_TOKENS, groups=None):
    """Prompts for every row of df, plus a log of what was retrieved (question_id, rank, retrieved_id, score)."""
    ex = retrieve(retriever, df, k, groups)
    prompts = [build_prompt(tok, q, e, ex_tokens) for q, e in zip(df['question'], ex)]
    log = pd.DataFrame([(qid, rank, e[0], round(e[3], 4))
                        for qid, es in zip(df['question_id'], ex) for rank, e in enumerate(es, 1)],
                       columns=['question_id', 'rank', 'retrieved_id', 'score'])
    return prompts, log


def generate_answers(model, tok, ids, prompts, out_path, batch_size=GEN_BATCH, max_new_tokens=MAX_NEW,
                     repetition_penalty=1.0, save_every=5):
    """Same as modelc_utils.generate_answers, but for ready-made prompts (the D prompt has retrieved pairs).

    Batches are built from the prompts sorted by length (stable), so a rerun makes the same batches.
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

    lens = [len(tok(p, add_special_tokens=False)['input_ids']) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: lens[i])  # sorted() is stable
    batches = [order[s:s + batch_size] for s in range(0, len(order), batch_size)]
    print(f'prompt tokens: median {sorted(lens)[len(lens) // 2]}, max {max(lens)}; {len(batches)} batches',
          flush=True)

    t0, n_new = time.time(), 0
    for bi, b in enumerate(batches):
        if all(ids[i] in done for i in b):
            continue
        enc = tok([prompts[i] for i in b], return_tensors='pt', padding=True,
                  add_special_tokens=False).to(model.device)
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
            print(f'  batch {bi + 1}/{len(batches)}  {len(done)}/{len(ids)} answers  {el / 60:.1f} min  '
                  f'{n_new / max(el, 1e-9):.0f} tok/s', flush=True)
    pred = pd.DataFrame({'question_id': ids, 'answer': [done[i] for i in ids]})
    pred.to_csv(out_path, index=False)
    if os.path.exists(part_path):
        os.remove(part_path)
    print(f'saved {out_path} ({len(pred)} answers)')
    return pred
