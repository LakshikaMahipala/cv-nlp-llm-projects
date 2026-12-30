# 07 · Aligning a small LLM with Direct Preference Optimization

This project fine-tunes `Qwen2.5-0.5B-Instruct` on human preference pairs from Anthropic HH-RLHF with **DPO**, using LoRA so it fits a free T4 GPU. It then checks whether people would actually prefer the new replies, by asking an **independent reward model** to judge base-model replies against DPO replies.

| | |
|---|---|
| **Policy** | Qwen/Qwen2.5-0.5B-Instruct + LoRA (r=16, all attention and MLP projections) |
| **Data** | Anthropic/hh-rlhf, helpful-base: 12k training pairs, held-out test prompts |
| **Algorithm** | DPO (Rafailov et al., 2023), β = 0.1, via TRL `DPOTrainer` |
| **Judge** | OpenAssistant/reward-model-deberta-v3-large-v2 (not used in training) |
| **Metrics** | held-out preference accuracy and reward margin; judge win-rate with a bootstrap 95 % CI; reply length |

## How DPO works

Classic RLHF trains a reward model and then runs PPO against it. DPO shows that the same goal can be optimised directly from preference pairs. For a prompt *x* with preferred reply *y_w* and rejected reply *y_l*:

```
loss = −log σ( β · [ (log π(y_w|x) − log π_ref(y_w|x)) − (log π(y_l|x) − log π_ref(y_l|x)) ] )
```

- π is the model being trained, and π_ref is the frozen starting model.
- The bracket is the **implicit reward margin**: how much more the policy has raised the preferred reply than the rejected one, relative to where it started.
- β controls how far the policy may drift from π_ref.
- With LoRA, π_ref is the same network with the adapters switched off, so only one copy of the weights sits in GPU memory.

## Data handling

HH-RLHF rows are raw strings (`\n\nHuman: … \n\nAssistant: …`). `dpo/data.py` parses them into chat messages and keeps a pair only when:
- both dialogues share every turn except the final assistant reply;
- the two final replies differ.

The pairs are passed in TRL's conversational format, so the model's own chat template is used. The coursework version fed raw text to base GPT-2, which has no chat format at all.

## Evaluation

1. **Preference accuracy** on held-out pairs: how often the trained policy gives the preferred reply a higher implicit reward than the rejected one (50 % = chance).
2. **Win rate:**
   - Both models answer 200 unseen test prompts with greedy decoding.
   - The DeBERTa reward model scores each reply.
   - The win rate is the share of prompts where the DPO reply scores higher, with a bootstrap 95 % CI.
3. **Length check:** DPO tends to make replies longer, so average length is reported next to the win rate. A win that comes only from length is visible this way.

## Results

> ⏳ **Pending a run on the Kaggle T4 (about 1.5 h).**

| Metric | Base (Qwen2.5-0.5B-Instruct) | After DPO |
|---|---|---|
| Held-out preference accuracy | 50 % (by definition) | – |
| Reward margin (chosen − rejected) | 0 | – |
| Mean judge reward | – | – |
| Win rate vs base (95 % CI) | – | – |
| Mean reply length (words) | – | – |

## How to run

```bash
pip install -r requirements.txt
python -m pytest -q tests      # parser tests + an offline DPO run on a tiny random model
python train_dpo.py --train-limit 12000
python evaluate_dpo.py --n 200
python app.py                  # side-by-side chat: base vs DPO
```

## Origin

Rebuilt from my NLP assignment 5 (AIT). That version ran DPO on GPT-2 with 5 % of the data and recorded no evaluation. This version adds:
- an instruction-tuned policy with its chat template;
- clean preference parsing;
- held-out metrics and an external judge, with an honest length analysis.
