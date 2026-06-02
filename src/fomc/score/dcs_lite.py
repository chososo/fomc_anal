"""DCS-lite: embedding-based hawk/dove scorer (buffer task T4.4).

This is the embedding stand-in for the (excluded) hidden-state DCS. It uses
OpenAI ``text-embedding-3-large`` embeddings and:

1. **dual-axis** — builds an *absolute* hawk-dove axis from anchor prompts and
   a *relative* (change) axis from relative prompts; statements are projected
   onto both.
2. a calibrated 1-D logistic head maps the absolute projection to a hawkishness
   probability in [0,1] (the score). Calibration is plain gradient descent on
   BCE, seeded, with a returned loss history so convergence is observable.
3. **delta-consistency** — checks that, for a member's time series, the change
   along the absolute axis agrees in sign with the relative-axis projection.

The embedding function is injected (``embed_fn``) so tests run offline.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

NAME = "dcs-lite"

HAWK_ANCHORS = [
    "This statement is hawkish and favors tighter monetary policy.",
    "The speaker wants higher interest rates to fight inflation.",
    "Policy should stay restrictive; inflation is too high.",
]
DOVE_ANCHORS = [
    "This statement is dovish and favors looser monetary policy.",
    "The speaker wants lower interest rates to support employment.",
    "Policy should ease; the labor market is weakening.",
]
REL_HAWK_ANCHORS = ["more hawkish than before", "shifting toward tighter policy"]
REL_DOVE_ANCHORS = ["more dovish than before", "shifting toward easier policy"]


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _axis(embed_fn, pos: Sequence[str], neg: Sequence[str]) -> np.ndarray:
    pe = np.asarray(embed_fn(list(pos)), dtype=float)
    ne = np.asarray(embed_fn(list(neg)), dtype=float)
    return _unit(pe.mean(axis=0) - ne.mean(axis=0))


class DCSLite:
    name = NAME

    def __init__(self, embed_fn: Callable[[list[str]], np.ndarray]):
        self.embed_fn = embed_fn
        self.abs_axis: np.ndarray | None = None
        self.rel_axis: np.ndarray | None = None
        self.w: float = 1.0
        self.b: float = 0.0
        self._mu: float = 0.0
        self._sd: float = 1.0

    # --- axes ---------------------------------------------------------------
    def fit_axes(self) -> None:
        self.abs_axis = _axis(self.embed_fn, HAWK_ANCHORS, DOVE_ANCHORS)
        self.rel_axis = _axis(self.embed_fn, REL_HAWK_ANCHORS, REL_DOVE_ANCHORS)

    def _ensure_axes(self) -> None:
        if self.abs_axis is None:
            self.fit_axes()

    def project_abs(self, texts: Sequence[str]) -> np.ndarray:
        self._ensure_axes()
        embs = np.asarray(self.embed_fn(list(texts)), dtype=float)
        return embs @ self.abs_axis

    def project_rel(self, texts: Sequence[str]) -> np.ndarray:
        self._ensure_axes()
        embs = np.asarray(self.embed_fn(list(texts)), dtype=float)
        return embs @ self.rel_axis

    # --- calibration (1-D logistic via gradient descent) --------------------
    def calibrate(
        self,
        texts: Sequence[str],
        labels: Sequence[str],
        epochs: int = 500,
        lr: float = 0.5,
        seed: int = 0,
    ) -> list[float]:
        """Fit projection -> P(hawkish). Returns BCE loss per epoch."""
        rng = np.random.default_rng(seed)
        proj = self.project_abs(texts)
        self._mu, self._sd = float(proj.mean()), float(proj.std() or 1.0)
        x = (proj - self._mu) / self._sd
        y = np.array([1.0 if lb == "hawkish" else 0.0 for lb in labels])

        w = float(rng.normal(0, 0.01))
        b = 0.0
        eps = 1e-9
        losses: list[float] = []
        for _ in range(epochs):
            p = _sigmoid(w * x + b)
            loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
            losses.append(float(loss))
            grad_w = np.mean((p - y) * x)
            grad_b = np.mean(p - y)
            w -= lr * grad_w
            b -= lr * grad_b
        self.w, self.b = float(w), float(b)
        return losses

    # --- scoring ------------------------------------------------------------
    def score(self, text: str) -> dict[str, object]:
        proj = self.project_abs([text])[0]
        x = (proj - self._mu) / self._sd
        s = float(_sigmoid(self.w * x + self.b))
        return {"score": s, "rationale": "embedding hawk-dove projection"}

    # --- delta-consistency --------------------------------------------------
    def delta_consistency(self, texts: Sequence[str]) -> float:
        """Fraction of consecutive steps where the change along the absolute
        axis agrees in sign with the relative-axis projection of the later
        statement. 1.0 = perfectly consistent.
        """
        if len(texts) < 2:
            return float("nan")
        a = self.project_abs(texts)
        r = self.project_rel(texts)
        agree = 0
        steps = 0
        for i in range(1, len(texts)):
            d_abs = a[i] - a[i - 1]
            if abs(d_abs) < 1e-12:
                continue
            steps += 1
            if np.sign(d_abs) == np.sign(r[i]):
                agree += 1
        return agree / steps if steps else float("nan")


def make_openai_embed_fn(model: str | None = None, client=None):  # pragma: no cover - network
    """Return an embed_fn backed by OpenAI embeddings (user-run)."""
    from ..config import get_secret

    model = model or get_secret("OPENAI_EMBED_MODEL") or "text-embedding-3-large"
    if client is None:
        from openai import OpenAI

        client = OpenAI(api_key=get_secret("OPENAI_API_KEY"))

    def embed_fn(texts: list[str]) -> np.ndarray:
        resp = client.embeddings.create(model=model, input=texts)
        return np.array([d.embedding for d in resp.data], dtype=float)

    return embed_fn
