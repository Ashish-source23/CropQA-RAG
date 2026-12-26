---
base_model: HuggingFaceTB/SmolLM2-1.7B-Instruct
library_name: peft
language: en
pipeline_tag: text-generation
---

# Model D: fine-tuned LLM with retrieval

LoRA adapter for `HuggingFaceTB/SmolLM2-1.7B-Instruct`, trained with QLoRA to give long-form answers to farming questions. The prompt also contains similar question-answer pairs from the train split. See the [project README](../../../../README.md) for the dataset, split and comparison with the other models.

## Training

| Setting | Value |
|---|---|
| Training rows | 13,504 (full train split) |
| LoRA | r = 16, alpha = 32, dropout = 0.05, all linear layers |
| Base model loading | 4-bit NF4, double quantization |
| Epochs / learning rate | 2 / 2e-4, cosine schedule |
| Batch size | 4, with 4 gradient accumulation steps |
| Maximum length | 3,072 tokens |
| Retrieved examples | 2 per prompt, each answer cut to 384 tokens |
| Retriever | `BAAI/bge-small-en-v1.5` over the train split; a training question never retrieves from its own near-duplicate group |
| Seed | 42 |

The loss covers answer tokens only. Settings were chosen on the validation slice of the train split. The full configuration is in `run_config.json`.

## Usage

Run from `QnA/code/`, with `BASE` set to the `QnA` folder. A GPU is required.

```python
import modelc_utils as U
import modeld_utils as D

tok = U.load_tokenizer()
model = U.load_for_generation(adapter=f'{BASE}/checkpoints/D/final')
retriever = D.load_retriever(BASE, train_df)            # train split rows
prompts, log = D.build_prompts(tok, retriever, questions_df)  # question_id, question
```

Reported answers use greedy decoding, repetition penalty 1.1, at most 1,500 new tokens and fp16 weights.

## Results

Frozen test split, 1,496 questions, scored with `evaluate.py`:

| ROUGE-L | BLEU | chrF | BERTScore F1 | BERTScore F1 (rescaled) |
|---|---|---|---|---|
| 0.176 | 6.41 | 32.35 | 0.846 | 0.089 |

## Limitations

- It scores below the retrieval baseline (Model A, dense: ROUGE-L 0.210).
- About 13% of its test answers repeat themselves.
- Doses and other figures can be wrong. Do not use the answers as farming advice without expert review.
- Retrieval can miss negation in a question, so the examples in the prompt may be about the opposite problem.

More detail is in the [error analysis](../../../reports/error_analysis.md).

Trained with PEFT 0.13.2.
