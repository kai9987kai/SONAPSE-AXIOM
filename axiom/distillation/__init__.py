"""Supervised perception and validated soft-label transfer."""
import torch
from torch.nn import functional as F


def loss(student, target, teacher=None, weight=0.35, temperature=2.0):
    task = F.cross_entropy(student, target)
    if teacher is None or weight == 0:
        return task
    goal = torch.softmax(teacher / temperature, dim=-1)
    response = torch.log_softmax(student / temperature, dim=-1)
    return (1 - weight) * task + weight * (temperature ** 2) * F.kl_div(
        response, goal, reduction="batchmean")
