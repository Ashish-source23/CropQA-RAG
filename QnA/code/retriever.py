"""Shared retriever for the team (Member 1).

Finds the training questions most similar to a query and returns their rows.
Used by: Model A (top-1 answer), Model B and Model D (top-k examples in the prompt).

Usage:
    import sys, json; sys.path.append('/content/drive/MyDrive/QnA/code')
    from retriever import Retriever
    choice = json.load(open('/content/drive/MyDrive/QnA/code/retriever_choice.json'))  # written by Model A
    r = Retriever(method='dense', model_name=choice['dense_model'])   # or Retriever(method='bm25')
    r.fit(train_df)                         # needs columns: question_id, question, final_answer
    hits = r.search(test_df['question'].tolist(), k=3)
"""
import re
import numpy as np
import pandas as pd

# Embedding models compared in Model A, with the input prefix each one expects
DENSE_MODELS = {
    'intfloat/multilingual-e5-small': 'query: ',          # e5 is trained with a 'query: ' prefix
    'BAAI/bge-small-en-v1.5': '',                         # no prefix for question-to-question similarity
    'sentence-transformers/all-MiniLM-L6-v2': '',         # no prefix
}


def _tokenize(text):
    # lowercase word tokens; \w keeps letters/digits of any script
    return re.findall(r'\w+', text.lower())


class Retriever:
    def __init__(self, method='bm25', model_name='intfloat/multilingual-e5-small', encoder=None, batch_size=64):
        assert method in ('bm25', 'dense'), "method must be 'bm25' or 'dense'"
        if method == 'dense':
            assert model_name in DENSE_MODELS, f'unknown model; add its prefix to DENSE_MODELS: {model_name}'
        self.method = method
        self.model_name = model_name
        self.prefix = DENSE_MODELS.get(model_name, '')
        self.encoder = encoder          # optional: pass an already-loaded model to avoid reloading it
        self.batch_size = batch_size

    # ---------- build the index from the TRAIN split only ----------
    def fit(self, df):
        self.df = df[['question_id', 'question', 'final_answer']].reset_index(drop=True)
        if self.method == 'bm25':
            from rank_bm25 import BM25Okapi
            self.index = BM25Okapi([_tokenize(q) for q in self.df['question']])
        else:
            if self.encoder is None:
                from sentence_transformers import SentenceTransformer
                self.encoder = SentenceTransformer(self.model_name)
            self.emb = self._encode(self.df['question'].tolist())
        return self

    def _encode(self, texts):
        # same prefix on both sides, because we compare questions with questions
        return self.encoder.encode([self.prefix + t for t in texts], batch_size=self.batch_size,
                                   normalize_embeddings=True, convert_to_numpy=True,
                                   show_progress_bar=False)

    # ---------- search ----------
    def _scores(self, queries):
        """Score matrix: one row per query, one column per training question."""
        if self.method == 'bm25':
            return np.vstack([self.index.get_scores(_tokenize(q)) for q in queries])
        return self._encode(queries) @ self.emb.T     # cosine similarity (vectors are normalised)

    def search(self, queries, k=1, exclude_ids=None, chunk=256):
        """Top-k training rows for each query.

        exclude_ids: optional list (one entry per query) of question_ids to skip,
                     e.g. the query's own id when searching the training set itself.
        Returns a DataFrame: query_idx, rank, question_id, question, final_answer, score.
        """
        rows = []
        id_arr = self.df['question_id'].to_numpy()
        for start in range(0, len(queries), chunk):
            S = self._scores(queries[start:start + chunk])
            for qi, s in enumerate(S, start=start):
                skip = set(exclude_ids[qi]) if exclude_ids is not None else set()
                n_take = k + len(skip)
                # stable sort on -score: ties keep training-set order, so results are reproducible
                top = np.argsort(-s, kind='stable')[:n_take]
                top = [j for j in top if id_arr[j] not in skip][:k]
                for rank, j in enumerate(top, start=1):
                    rows.append((qi, rank, j, float(s[j])))
        out = pd.DataFrame(rows, columns=['query_idx', 'rank', 'train_pos', 'score'])
        out = out.join(self.df, on='train_pos').drop(columns='train_pos')
        return out[['query_idx', 'rank', 'question_id', 'question', 'final_answer', 'score']]
