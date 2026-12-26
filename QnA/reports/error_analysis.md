# Error analysis (Member 2, Karan)

5 Nov 2026 · Models A_bm25, A_dense, B, B_rag on the frozen 1,496-question test split.
**C and D are not included yet**: their per-question files were not in `reports/per_question/` when this was written. Re-running the script adds them automatically.

*Corrected 5 Nov 2026: three statements were fixed (section 3, one bullet; section 7, two sentences). The numbers are unchanged. The original file is in `reports/superseded/`.*

**Where the numbers come from.** All scores are `evaluate.py` per-question scores (`reports/per_question/*_test.csv`), and the predictions match the scored files (MD5s match `reports/scores.csv`). All other counts come from `code/error_analysis.py` (CPU, about 10 seconds):

```
!python "/content/drive/MyDrive/QnA/code/error_analysis.py"
```

ROUGE-L means ROUGE-L F1. "BERTScore resc." is BERTScore F1 rescaled with the official baseline, where 0 is roughly a random answer.

---

## 1. Summary

| Model | ROUGE-L | BERTScore F1 | BERTScore resc. | ROUGE-L precision | ROUGE-L recall | Median words |
|---|---|---|---|---|---|---|
| A_bm25 | 0.185 | 0.846 | 0.086 | 0.207 | 0.204 | 418 |
| **A_dense** | **0.210** | **0.852** | **0.126** | 0.231 | **0.234** | 425 |
| B | 0.152 | 0.833 | 0.008 | 0.184 | 0.155 | 347 |
| B_rag | 0.172 | 0.844 | 0.077 | **0.244** | 0.172 | 275 |
| *Reference* | | | | | | *415* |

Paired differences, with bootstrap 95% CIs over questions (seed 42):

| Comparison | ROUGE-L | BERTScore resc. | First model better on |
|---|---|---|---|
| B_rag − B | +0.020 [+0.016, +0.023] | +0.070 [+0.062, +0.076] | 58% / 74% of questions |
| A_dense − B_rag | +0.038 [+0.032, +0.044] | +0.049 [+0.040, +0.057] | 62% / 59% |
| A_dense − A_bm25 | +0.025 [+0.018, +0.031] | +0.039 [+0.032, +0.047] | 46% / 49% |
| A_dense − B | +0.057 [+0.051, +0.064] | +0.118 [+0.109, +0.127] | 67% / 78% |

All four differences are clearly above zero. The ranking is A_dense > A_bm25 > B_rag > B on every metric.

The ranking flips on individual questions, though. On ROUGE-L, each model is best on this many questions: A_bm25 508, A_dense 454, B_rag 338, B 196. So no model is best on most questions.

**Main findings**

1. **Without training, the LLM is generic.** B's rescaled BERTScore (0.008) is about the level of a random answer. Its answers are fluent and sensible, but they are not the answers this dataset gives.
2. **Retrieved examples help, mostly by copying.** B_rag beats B, and the more B_rag copies from its examples, the higher it scores. But 49% of the numbers it copies are not in the reference (section 5).
3. **Answer length explains much of the gap.** The LLMs write shorter answers (275–347 words against 415), so their recall is lower than their precision (section 2).
4. **Retrieval fails on negated questions.** A_dense retrieves a question without the negation 76% of the time, and its score drops from 0.211 to 0.146 (section 4).
5. **B_rag has generation problems.** 18% of its answers repeat themselves, against 3 of the 1,496 references (section 7).

---

## 2. Length: the LLMs say less, so they miss content

ROUGE-L by reference-answer length:

| Reference length (words) | n | A_bm25 | A_dense | B | B_rag |
|---|---|---|---|---|---|
| < 250 | 327 | 0.169 | 0.188 | 0.151 | 0.181 |
| 250–412 | 417 | 0.197 | 0.216 | 0.165 | 0.184 |
| 412–916 | 606 | 0.187 | 0.218 | 0.151 | 0.167 |
| > 916 | 146 | 0.176 | 0.205 | **0.124** | **0.135** |

- B_rag is almost as good as A_dense on **short** references (0.181 vs 0.188). The gap widens as answers get longer, and B loses the most on the longest ones.
- The LLMs' precision is higher than their recall:
  - B: ROUGE-L 0.184 vs 0.155, BERTScore 0.847 vs 0.819
  - B_rag: ROUGE-L 0.244 vs 0.172

  What they write is often relevant, but they leave out much of what the expert covers (dose tables, several pests, follow-up steps).
- BERTScore is computed on the **whole** answer (510-token windows, no truncation). The usual 512-token cut would have hidden this effect for the 146 answers over 916 words.

## 3. Retrieval similarity: A only works when a close match exists

ROUGE-L by how close the nearest training question is (bge-small top-1 cosine, in quartiles; edges 0.72 / 0.847 / 0.879 / 0.908 / 0.996):

| Nearest training question | A_bm25 | A_dense | B | B_rag |
|---|---|---|---|---|
| Q1 (least similar) | 0.159 | 0.165 | 0.155 | 0.159 |
| Q2 | 0.180 | 0.192 | 0.155 | 0.166 |
| Q3 | 0.191 | 0.222 | 0.148 | 0.174 |
| Q4 (most similar) | 0.210 | **0.260** | 0.151 | 0.187 |

- **For the least similar quarter of questions, all four models score about the same (0.155–0.165).** Copying a retrieved answer is then no better than the zero-shot LLM.
- A_dense gains +0.095 from Q1 to Q4, and B_rag +0.028. B stays flat, as expected, since it uses no retrieval.
- This supports the folder rule against a fixed similarity cut-off: even the lowest match is 0.72, and scores change smoothly across quartiles with no clear break.
- In 14 cases A_dense scores ROUGE-L ≥ 0.9, because the training set has a very similar answer under a differently worded question. The split also groups identical answers, so these training answers are very similar to, but not exactly the same as, the test answers.
- The unseen set is easier for retrieval: 58% of its questions have a near-duplicate in training (team deck, slide 4). So test scores understate how well A and B_rag will do there.

## 4. Negation: retrieval ignores "no" and "not"

29 test questions contain a negation (no, not, without, lack, cannot, …).

| | A_bm25 | A_dense | B | B_rag |
|---|---|---|---|---|
| No negation (1,467) | 0.186 | 0.211 | 0.152 | 0.172 |
| **Negation (29)** | 0.156 | **0.146** | 0.146 | 0.144 |

- A_dense loses the most (−0.065) and falls to B's level. For **22 of the 29** negated questions, the question it retrieves has no negation word at all (A_bm25: 11 of 29). Word embeddings treat "no growth" as close to "growth".
- Examples (A_dense ROUGE-L in brackets):
  - **"NO GROWTH IN POTATO"** → retrieved *"How to decrease growth in potato?"* (0.063). A_dense answers how to *control overgrowth*, the opposite of what the farmer needs. B_rag, which sees the same kind of examples but reads the question itself, correctly writes "To increase growth in potato plants…".
  - "Why is papaya **not** bearing fruit?" → *"…causes of fruit cracking in papaya…"* (0.138)
  - "TELL ME BOTTLE GOURD MORE GROWTH FLOWER ARE **NOT** COMING" → *"TELL ME AVAILABILITY OF BOTTLE GOURD SEED"* (0.096)
  - "How many days should there be **no** contact with water after weed spraying in paddy?" → *"After applying weedicide… when can water be filled?"* (0.209). That's a related question, so this kind of mismatch isn't always harmful.
- With only 29 questions, the scores in this section are a clear warning sign rather than precise estimates.

## 5. Specific facts: B_rag copies numbers, often the wrong ones

Numbers in an answer (doses, rates, days, intervals) are where a wrong answer is most harmful to a farmer.

| | Answers with numbers | Numbers per answer | Share of its numbers also in the reference |
|---|---|---|---|
| A_bm25 | 98% | 15.9 | 37% |
| A_dense | 98% | 17.4 | 40% |
| B | 98% | 8.6 | 48% |
| B_rag | 95% | 11.1 | 45% |
| Reference | 98% | 16.3 | |

How much B_rag copies from its 3 retrieved examples:

- On average, **39%** of its 8-word phrases appear in the examples, and **40%** of its answers are more than half copied.
- **92%** of the numbers in B_rag's answers come from the examples, and **49%** of those copied numbers are not in the reference.
- Copying is rewarded by the metrics. B_rag's ROUGE-L is 0.149 when it copies under 10%, and 0.188 when it copies over 50%.

**Example: wrong nutrient.** *"What are the symptoms of potassium (potash) deficiency in bitter gourd, and how can it be managed in Odisha?"*

- B_rag recommends *"Apply 50–100 kg potash/ha … through 109–217 kg Urea/ha"*. Urea is a **nitrogen** fertilizer; it contains no potash. The model copied the dose line word for word from the **nitrogen** section of its top retrieved example (*"common nutrient deficiencies in bitter gourd"*: "50–100 kg N/ha … through 109–217 kg Urea/ha"), and only swapped "N" for "potash".
- The reference never mentions Urea. ROUGE-L is still 0.194, above B_rag's average.

Overlap metrics can't tell a correct dose from a copied wrong one. This is a real risk for the submitted models, and it could matter if the hidden metric checks facts.

The lower numbers for A (37–40%) are expected: A gives the full answer to a *different* question, so its numbers fit that question rather than this one.

## 6. Place names: echoed, not used

458 questions (31%) name a state, for example Odisha or Punjab.

| | A_bm25 | A_dense | B | B_rag | Reference |
|---|---|---|---|---|---|
| Answer mentions that state | 37% | 47% | **94%** | 88% | 62% |

B repeats the state from the question ("…in Odisha") more often than the experts do, but it doesn't give **local** content: district names, state-university varieties, Indian product names and doses. Retrieved answers carry that local detail, which is part of why A scores higher even when it names a different state.

## 7. Generation problems (compared with the human-written references)

| | Empty / fallback | Repeats itself (< 70% distinct 8-word phrases) | Ends with "..." | Over 1,000 words |
|---|---|---|---|---|
| A_bm25 / A_dense | 0 / 0 | 0 / 0 | 0 / 0 | 124 / 138 |
| B | 0 | 52 | 0 | 11 |
| **B_rag** | 0 | **268** | **51** | 76 |
| Reference | 0 | 3 | 0 | 107 |

- **Repetition loops:** 268 B_rag answers (18%) and 52 B answers (3.5%) repeat themselves heavily (fewer than 70% of their 8-word phrases are distinct). The references almost never do this (3 of 1,496). Model B used greedy decoding with `repetition_penalty=1.0`, which allows these loops. Model C used 1.1 and fp16 generation, so B and C also differ in decoding. A mild penalty or `no_repeat_ngram_size` could reduce the loops, but it would have to be chosen on the validation slice, not on test.
- **51 B_rag answers end with "..."**, copied from our own prompt: each retrieved answer was cut to 400 tokens and marked with " ...". The model imitated that marker. A future run should cut examples at a sentence end and leave out the marker.
- No model produced an empty answer, so `evaluate.py`'s checks never had to reject one.

## 8. Question type

ROUGE-L by keyword-based question type (first matching rule wins; approximate):

| Type | n | A_bm25 | A_dense | B | B_rag |
|---|---|---|---|---|---|
| Cultivation / practice | 332 | 0.169 | 0.197 | 0.154 | 0.166 |
| Other | 304 | 0.190 | 0.204 | 0.147 | 0.168 |
| Nutrient / fertilizer | 218 | 0.198 | 0.223 | 0.160 | 0.188 |
| Pest / insect | 204 | 0.191 | 0.220 | 0.144 | 0.171 |
| Disease | 202 | 0.180 | 0.222 | 0.152 | 0.175 |
| Variety / seed | 158 | 0.188 | 0.197 | 0.157 | 0.166 |
| Weed | 78 | 0.187 | 0.214 | 0.153 | 0.168 |

- The ranking is the same for every type, so no category stands out.
- A_dense gains the most on **pest and disease** questions (+0.07 over B), where the answers follow standard templates (symptoms, ETL, chemical control).
- Its gain is smallest on **variety** questions (+0.04), where the right answer depends on the region and season.

## 9. What this means for C, D and the submission

- **Beat A_dense, not just B.** It is the strongest baseline: ROUGE-L 0.210, rescaled BERTScore 0.126.
- **Check D for copied facts.** D is fine-tuned *with* retrieved examples, so it may copy wrong doses as B_rag does. Look at nutrient-deficiency questions like the potash case.
- **Check C and D for repetition loops** using section 7's measure. If they loop, choose a repetition setting on the validation slice.
- **Negated questions** (section 4) are a known weakness of every model that uses the retriever (A, B_rag, D).
- **Limitations of this analysis:**
  - Question types and negation use keyword rules.
  - Number matching is exact string matching, so "2%" and "2 per cent" count as different.
  - Overlap metrics punish correct paraphrases. B's sensible but differently worded answers score low.
