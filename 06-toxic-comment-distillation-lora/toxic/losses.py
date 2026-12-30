"""Knowledge distillation loss (Hinton et al., 2015).

L = alpha * CE(student, y) + (1 - alpha) * T^2 * KL(softmax(t/T) || softmax(s/T))
The T^2 factor keeps gradient magnitudes comparable when T changes.
"""
import torch
import torch.nn.functional as F


def kd_loss(student_logits, teacher_logits, labels, alpha: float = 0.5, T: float = 2.0):
    hard = F.cross_entropy(student_logits, labels)
    soft = F.kl_div(F.log_softmax(student_logits / T, -1), F.softmax(teacher_logits / T, -1),
                    reduction="batchmean") * T * T
    return alpha * hard + (1 - alpha) * soft
