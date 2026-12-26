# AgriQA: Retrieval and QLoRA Fine-Tuning for Long-Form Question Answering

A question-answering project on a farming and crop Q&A dataset. It compares four approaches on one frozen data split: nearest-question retrieval, a zero-shot LLM, a QLoRA fine-tuned LLM, and a fine-tuned LLM with retrieved examples in its prompt.

This NLP project explores how well small language models can give long, practical answers to farming questions, and whether fine-tuning, retrieval or both help most. It uses 15,000 question-answer pairs with a 90/10 train/test split, plus 1,000 unseen queries for final inference.

## Approach

| Model | Description | Role |
|---|---|---|
| **A. Retrieval** | Returns the answer of the most similar training question, using BM25 or `bge-small-en-v1.5` embeddings | Baseline |
| **B. Zero-shot LLM** | A small instruct model with no training, prompted with the question alone and with retrieved examples | Baseline |
| **C. Fine-tuned LLM** | QLoRA fine-tuning on the train split, question to answer | Candidate |
| **D. Fine-tuned + retrieval** | QLoRA fine-tuning with similar Q&A pairs in the prompt | Candidate |

```mermaid
flowchart LR
    Q[15,000 Q&A pairs] --> S[Frozen group-aware split]
    S --> TR[Train: 13,504]
    S --> TE[Test: 1,496]
    TR --> A[A: Retrieval]
    TR --> C[C: QLoRA]
    TR --> D[D: QLoRA + retrieval]
    A -- similar Q&A pairs --> B[B: Zero-shot LLM]
    A -- similar Q&A pairs --> D
    A & B & C & D --> E[Shared evaluation script]
    TE --> E
```

## Dataset

| Item | Value |
|---|---|
| Labelled Q&A pairs | 15,000 |
| Train / test split | 13,504 / 1,496 |
| Unseen queries | 1,000 |
| Questions in Latin script | 99.9% (all but 14) |
| Median answer length | 412 words (90th percentile: 916) |
| Unseen questions with a near-duplicate in the training data | 58.4% |
| Questions that appear with more than one different answer | 424 |

These findings shaped the design:

- **Long answers** affect training sequence length, generation time and scoring. BERTScore, for example, truncates at 512 tokens by default.
- **Near-duplicates** are kept out of the test split by grouping them before splitting. Test scores are therefore expected to be lower than scores on the unseen set.
- **Source links** in the data cannot be opened, so retrieval runs over the training Q&A pairs only.

## Project phases

### Phase 1: Data preparation and setup
- Cleaned the data and explored answer lengths, scripts, duplicates and sources.
- Created and froze the group-aware 90/10 split.
- Defined a shared scorer covering ROUGE-L, BLEU, chrF and BERTScore. Several metrics are used because no single one captures the quality of long answers.
- Set the criteria for the base LLM: instruct models of 1.5B to 3B parameters, judged on long English answers and generation speed on a free T4 GPU.
- Planned a QLoRA pipeline that saves checkpoints during training and resumes after a disconnect.

#### Base model selection

Models B, C and D all use **`HuggingFaceTB/SmolLM2-1.7B-Instruct`** (Apache-2.0, 8,192-token context). It was chosen from six candidates, each answering the same 200 validation questions zero-shot, with greedy decoding and 4-bit loading on one A100 GPU.

| Model | ROUGE-L | Projected hours for 2,496 answers | Median answer words (reference: 412) | Train rows over 2,048 tokens | Peak VRAM (GB) |
|---|---|---|---|---|---|
| **SmolLM2-1.7B-Instruct (selected)** | **0.1594** | **3.42** | 351 | 4.1% | 3.54 |
| Phi-3.5-mini-instruct (3.8B) | 0.1535 | 6.06 | 460 | 7.0% | 7.26 |
| Qwen2.5-3B-Instruct | 0.1531 | 5.49 | 481 | 3.7% | 2.46 |
| Qwen2.5-1.5B-Instruct | 0.1520 | 4.32 | 435 | 3.7% | 1.61 |
| Llama-3.2-3B-Instruct | 0.1516 | 3.80 | 412 | 3.3% | 3.26 |
| Granite-3.1-2B-Instruct | 0.1494 | 5.51 | 348 | 7.2% | 2.60 |

- **Why SmolLM2:** it had the highest ROUGE-L and the shortest projected generation time for the 1,496 test and 1,000 unseen questions. It also costs about half as much to train as the 3B models.
- **Limits of the comparison:** the ROUGE-L gaps are small for a 200-question sample, and the check was zero-shot only, so it does not show which model is best after fine-tuning. These are selection scores, not final results.
- **Effect on later phases:** Model C truncates training rows at 2,048 tokens. Retrieval prompts for Models B and D must keep the examples, question and answer within the 8,192-token context.

Full details are in [model_choice.md](QnA/reports/model_choice.md).

### Phase 2: Retrieval baseline (Model A)
- Compared BM25 with three embedding models on a validation slice taken from the train split.
- Selected `bge-small-en-v1.5` and saved the choice for reuse by the other models.

### Phase 3: Zero-shot baseline (Model B)
- Uses the chosen base model without training, in question-only and retrieval-augmented settings.

### Phase 4: Fine-tuned LLM (Model C)
- Applies QLoRA to the 13,504-row train split, mapping each question directly to its answer.

### Phase 5: Fine-tuning with retrieval (Model D)
- Adds retrieved Q&A pairs to the training and inference prompts.
- Excludes each training question from its own retrieval results.
- Applies no fixed similarity cut-off. `bge` scores cluster high (median 0.879, minimum 0.72 on the test split), so a threshold does not separate good matches from bad ones.

### Phase 6: Evaluation, reproducibility and final inference
- Scores all models with the same script and analyses their errors.
- Regenerates answers in a fresh session to confirm the reported numbers.
- Produces the final CSV for the 1,000 unseen queries.

## Results

### Retriever selection

ROUGE-L on 1,342 validation questions:

| Retriever | ROUGE-L |
|---|---|
| **`bge-small-en-v1.5` (selected)** | **0.2033** |
| `all-MiniLM-L6-v2` | 0.1994 |
| `multilingual-e5-small` | 0.1970 |
| BM25 | 0.1805 |

`bge-small-en-v1.5` scored highest, about 13% above BM25 in relative terms. Its lead over `all-MiniLM-L6-v2` is not statistically significant.

These are validation scores used to choose the retriever. Test-split scores for Models A to D are not listed here yet.

### Known limitation

Embedding retrieval can miss negation. For example, "NO GROWTH IN POTATO" was matched to "How to decrease growth in potato?", which asks for the opposite.

## Repository structure

```text
CropQA-RAG/QnA/
            ├── code/           Notebooks and scripts for data, models, evaluation and inference
            ├── splits/         Frozen train and test question IDs
            ├── checkpoints/    Fine-tuned checkpoints for Models C and D
            ├── preds/          Model answers for the validation, test and unseen sets
            └── reports/        EDA figures, retriever comparison and analysis
    ├──Results_QnA.xlsx         Answer to unseen questions
```

Main files in `QnA/QnA/code/`:

| File | Purpose |
|---|---|
| `Task1_Data_EDA_Split.ipynb` | Data exploration and split |
| `ModelA_Retrieval_Baseline.ipynb`, `retriever.py` | Model A |
| `ModelB_ZeroShot.ipynb` | Model B |
| `ModelC_QLoRA.ipynb`, `modelc_train.py`, `modelc_generate.py` | Model C |
| `modeld_train.py`, `modeld_generate.py` | Model D |
| `evaluate.py`, `error_analysis.py` | Scoring and error analysis |
| `Inference_AllModels.ipynb` | Inference notebook |

## Running the notebooks

The workflow was designed for Google Colab with a T4 GPU.

1. Copy the contents of `CropQA-RAG/QnA/` to `MyDrive/QnA` in Google Drive.
2. Open a notebook in Colab, select a GPU runtime and mount Drive. The shared project path is `/content/drive/MyDrive/QnA`.
3. Use the files in `splits/` unchanged so that results stay comparable.

## Evaluation rules

- Every model trains on, or retrieves from, the same 13,504-row train split.
- Models and settings are chosen on a validation slice of the train split, never on the test split.
- All reported scores come from `evaluate.py` on the frozen split.
- Reported runs use fixed seeds and greedy decoding.
