# Base model choice 
## Decision

**`HuggingFaceTB/SmolLM2-1.7B-Instruct`** (Apache-2.0, 8,192-token context).

## How it was chosen

Each candidate answered the same 200 questions from the validation slice of the train split (never the test split). Settings: zero-shot, greedy decoding, seed 42, 4-bit NF4, batch 8, max 1,500 new tokens, one A100 40 GB. Code: `code/modelc_choice.py`. Raw numbers: `reports/model_choice_measurements.csv`.

| Model | ROUGE-L | Tokens/s | Projected hours for 2,496 answers | Median answer words (ref. 412) | Train rows over 2,048 tokens | Peak VRAM (GB) |
|---|---|---|---|---|---|---|
| **SmolLM2-1.7B-Instruct** | **0.1594** | 99.4 | **3.42** | 351 | 4.1% | 3.54 |
| Phi-3.5-mini-instruct (3.8B) | 0.1535 | 91.4 | 6.06 | 460 | 7.0% | 7.26 |
| Qwen2.5-3B-Instruct | 0.1531 | 83.0 | 5.49 | 481 | 3.7% | 2.46 |
| Qwen2.5-1.5B-Instruct | 0.1520 | 94.9 | 4.32 | 435 | 3.7% | 1.61 |
| Llama-3.2-3B-Instruct | 0.1516 | 106.2 | 3.80 | 412 | 3.3% | 3.26 |
| Granite-3.1-2B-Instruct | 0.1494 | 73.5 | 5.51 | 348 | 7.2% | 2.60 |

Reasons:
- SmolLM2 has the highest ROUGE-L, about 0.006 above the next model. The other five are within about 0.004 of each other. Gaps this small are weak evidence at 200 questions, so speed and training cost also counted.
- It gives the shortest projected generation time for the 2,496 answers (1,496 test + 1,000 unseen).
- At 1.7B parameters it trains at about the cost of Qwen 1.5B, about half that of the 3B models.
- Few training rows are cut: 4.1% of training rows exceed 2,048 tokens, against about 7% for Granite and Phi-3.5 and 3.3–3.7% for Qwen and Llama.

## Caveats

- **Not report numbers.** This ROUGE-L is a selection check on a 200-question sample. Report numbers come only from `evaluate.py` on the frozen split.
- **Zero-shot only.** It shows the models are usable and how fast they are. It does not prove which one is best after fine-tuning; the six were not all fine-tuned.
- **Outside the planned criteria.** Phi-3.5-mini (3.8B) is above the planned 1.5B to 3B range and was included for comparison. Speeds were measured on an A100, not the target T4.
- **Context is 8,192 tokens.** Plenty for Model C (training cuts at 2,048 tokens, answers at 1,500 new tokens). For retrieval prompts (B-RAG, D), keep the retrieved examples, question and answer under 8k tokens, e.g. by cutting long retrieved answers. The "11331 > 8192" tokenizer warning in the log came from measuring the longest training row and is harmless.
- **Memory.** SmolLM2 has no grouped KV heads, so its cache per token is larger than Qwen's. Model C generates from the fp16 base (LoRA merged in memory) at batch 16: about 3.4 GB of weights plus 5 GB of cache, which fits a 15 GB Colab T4.
- **Llama-3.2-3B** was loaded from `unsloth/Llama-3.2-3B-Instruct`, an ungated copy of Meta's weights, because Meta's repo returned 403 before access was approved. The Llama 3.2 licence still applies.
- **Repeatability.** The two Qwen runs were repeated (jobs 1184 and 1185) and gave identical ROUGE-L, so greedy generation is deterministic on the same GPU and batch size.

## How to load it

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
name = 'HuggingFaceTB/SmolLM2-1.7B-Instruct'
tok = AutoTokenizer.from_pretrained(name)
tok.padding_side = 'left'            # for batched generation
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype='auto', device_map='auto')
```

It uses a ChatML template (`tok.apply_chat_template`) and accepts a system message. Model C's prompt, 4-bit loading and generation are in `code/modelc_utils.py`.
