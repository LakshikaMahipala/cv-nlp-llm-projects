# 06 · Toxic comment detection: distillation vs LoRA

This project compares three ways of producing a toxic-comment classifier from a 12-layer BERT:
- **full fine-tuning** (the teacher);
- **knowledge distillation** into 6-layer students initialised from the teacher's odd or even layers;
- **LoRA** adapters.

Each method is judged with metrics that are honest about class imbalance.

| | |
|---|---|
| **Dataset** | `OxAISH-AL-LLM/wiki_toxic` (Jigsaw Wikipedia comments, binary): 127,656 train / 31,915 val / 63,978 test, ≈9–10 % toxic |
| **Teacher** | `bert-base-uncased`, 12 layers, 109M params, fully fine-tuned |
| **Students** | 6 layers (≈67M), layers {1,3,…,11} or {2,4,…,12} copied from the teacher, trained with a KD loss |
| **LoRA** | rank 8 on query/value + classifier; ≈0.3M trainable parameters |
| **Metrics** | toxic-class precision / recall / F1, PR-AUC, macro-F1, accuracy; threshold tuned on validation |

## The accuracy trap (and why the original numbers were misleading)

About 90 % of comments are non-toxic, so a model that **always says "non-toxic" scores ≈90 % accuracy** while catching zero toxic comments.

The coursework model reported 89.6 % accuracy on 31,915 comments, which is exactly that baseline, and the LoRA run reported 36 %, which is worse than chance. This project therefore:
- reports **toxic-class F1 and PR-AUC** as the main metrics, with the majority-class baseline printed next to them;
- picks the decision threshold on the **validation** split, never on test, and reports results both at 0.5 and at the tuned threshold;
- uses the `peft` library for LoRA with `task_type=SEQ_CLS`, so the new classification head is trainable. (The original froze everything except the adapters, *including the randomly initialised classifier*, which is why it collapsed.)

## Knowledge distillation

The student learns from the gold label and from the teacher's softened probabilities:

```
L = α · CE(student, y) + (1 − α) · T² · KL( softmax(teacher/T) ‖ softmax(student/T) )      α = 0.5, T = 2
```

The temperature T reveals the teacher's "dark knowledge" (how close to toxic a comment is), and T² keeps the gradient scale constant (Hinton et al., 2015). The students start from real teacher layers rather than random weights. Comparing odd and even layers asks whether lower or upper layers carry more of what the task needs.

## Results

> ⏳ **Pending a run on the Kaggle T4 (about 2.5 h).** `compare.py` prints this table.

| Method | Params | Trainable | Toxic F1 | PR-AUC | Macro-F1 | Accuracy | Latency (bs 32) |
|---|---|---|---|---|---|---|---|
| Majority baseline | – | – | 0.0 | – | – | ≈90 | – |
| Teacher (12 layers) | 109M | 109M | – | – | – | – | – |
| Student, odd layers | 67M | 67M | – | – | – | – | – |
| Student, even layers | 67M | 67M | – | – | – | – | – |
| LoRA (r=8) | 110M | 0.3M | – | – | – | – | – |

## How to run

```bash
pip install -r requirements.txt
python -m pytest -q tests          # layer selection, LoRA trainable set, KD loss, metric checks
python train.py --method teacher
python train.py --method distill_odd
python train.py --method distill_even
python train.py --method lora
python compare.py
python app.py --model results/distill_odd/model
```

## Origin

Rebuilt from my NLP assignment 7 (AIT), with the same research question asked properly: fair metrics, a working LoRA setup, and validation-only threshold selection.
