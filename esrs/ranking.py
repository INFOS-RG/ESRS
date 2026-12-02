"""Scoring rule of ESRS: Score(u,i;a) = a*Rel(u,i) + (1-a)*Eco(i)."""
from __future__ import annotations
import numpy as np


def _unit_rows(E):
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)


def score_matrix(P, E, eco, alpha):
    """(U, I) matrix of Score(u,i;alpha) with cosine relevance Rel(u,i)."""
    cos = P @ _unit_rows(E).T
    return alpha * cos + (1.0 - alpha) * eco[None, :]
