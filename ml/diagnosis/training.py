"""Fitting the model: the healthy baseline by least squares, the signatures by a softmax.

Both problems are convex and small, so NumPy is all the machinery they need, and a rerun on
the same episodes gives the same model. The threshold is not fitted with the weights:
it is set on episodes the weights have never seen, where no healthy minute may pass for a
fault.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from insight.model import (
    HEALTHY,
    DiagnosisModel,
    baseline_terms,
    rectified,
)
from insight.monitor import JUDGE_EVERY_S
from insight.readiness import LoadGate
from insight.signals import SIGNAL_NAMES, Matrix
from insight.windows import WINDOW_S, summarize

from ml.diagnosis.episodes import FAULTS, Episode

LABELS: tuple[str, ...] = (HEALTHY, *FAULTS)
# A window with less of the fault than this in it belongs to neither class, and neither does
# one soon after the repair: a valve that lets go shakes the unit for some minutes.
FAULT_SHOWS_AFTER_S = 40.0
RECOVERY_S = 240.0
# Telemetry may skip steps at high simulation speed: every fourth minute is taken thinner.
THINNING = (1, 1, 1, 2)
# Healthy scatter as the model may count on it. The simulated positioners are perfect; real
# ones hold a command to about half a percent.
MIN_SCATTER = {name: 0.005 for name in SIGNAL_NAMES if name.endswith("_valve_vs_command")}
RIDGE = 1.0e-6
# Weight of the penalty on large signature weights, per training window.
SHRINKAGE = 2.0e-4
MAX_NEWTON_STEPS = 60
SMALLEST_STEP = 1.0e-6
CONVERGED = 1.0e-9
PERSISTENCE = 3
THRESHOLDS = np.concatenate([np.arange(0.50, 0.99, 0.01), 1.0 - np.logspace(-2, -4, 21)])


@dataclass(frozen=True)
class Windows:
    """The judged minutes of many episodes, side by side."""

    signals: Matrix
    points: Matrix
    motions: Matrix
    labels: np.ndarray
    episode: np.ndarray


def cut(episodes: Sequence[Episode]) -> Windows:
    """Every minute the running service would judge, with its true label."""
    summaries, labels, owners = [], [], []
    length, stride = int(WINDOW_S), int(JUDGE_EVERY_S)
    for index, episode in enumerate(episodes):
        gate = LoadGate()
        for end in range(length, len(episode.rows) + 1, stride):
            taken = slice(end - length, end, THINNING[end // stride % len(THINNING)])
            window = summarize(episode.times_s[taken], episode.rows[taken])
            now = float(episode.times_s[end - 1])
            if gate.reason_to_wait(now, window):
                continue
            label = _label(episode, now)
            if label is not None:
                summaries.append(window)
                labels.append(label)
                owners.append(index)
    return Windows(
        signals=np.array([window.signals for window in summaries]),
        points=np.array([window.point for window in summaries]),
        motions=np.array([window.motion for window in summaries]),
        labels=np.array(labels),
        episode=np.array(owners),
    )


def _label(episode: Episode, end_s: float) -> str | None:
    """What the window that ends at `end_s` shows; None when it is neither."""
    if episode.onset_s is None or end_s <= episode.onset_s:
        return HEALTHY
    if episode.repaired_s is not None and end_s > episode.repaired_s:
        return HEALTHY if end_s >= episode.repaired_s + RECOVERY_S else None
    return episode.plan.label if end_s >= episode.onset_s + FAULT_SHOWS_AFTER_S else None


def fit(windows: Windows) -> DiagnosisModel:
    """The baseline and the signatures; the threshold is still open (1.0)."""
    healthy = windows.labels == HEALTHY
    terms = baseline_terms(windows.points, windows.motions)
    a, b = terms[healthy], windows.signals[healthy]
    baseline = np.linalg.solve(a.T @ a + RIDGE * len(a) * np.eye(a.shape[1]), a.T @ b)
    scatter = np.maximum(
        (b - a @ baseline).std(axis=0),
        [MIN_SCATTER.get(name, 0.0) for name in SIGNAL_NAMES],
    )
    model = DiagnosisModel(
        version="",
        labels=LABELS,
        baseline=baseline,
        scatter=scatter,
        weights=np.zeros((len(LABELS), 2 * len(SIGNAL_NAMES))),
        bias=np.zeros(len(LABELS)),
        point_low=windows.points[healthy].min(axis=0),
        point_high=windows.points[healthy].max(axis=0),
        threshold=1.0,
        persistence=PERSISTENCE,
    )
    inputs = rectified(np.clip((windows.signals - terms @ baseline) / scatter, -12.0, 12.0))
    weights, bias = _softmax(inputs, windows.labels)
    return replace(model, weights=weights, bias=bias)


def _softmax(inputs: Matrix, labels: np.ndarray) -> tuple[Matrix, Matrix]:
    """Multinomial logistic regression by Newton's method, every label counted alike.

    The problem is convex and has a few hundred unknowns, so the whole Hessian fits in
    memory and a dozen steps reach the one optimum: the same episodes give the same model.
    """
    x = np.column_stack([inputs, np.ones(len(inputs))])
    truth = (labels[:, None] == np.array(LABELS)[None, :]).astype(np.float64)
    balance = (truth / np.maximum(truth.sum(axis=0), 1.0)).sum(axis=1) / len(LABELS)
    # The bias is all but free: only its common shift, which changes nothing, is pinned down.
    penalty = np.append(np.full(inputs.shape[1], SHRINKAGE), SHRINKAGE * 1.0e-3)
    many, width = len(LABELS), x.shape[1]

    def shares_and_loss(theta: Matrix) -> tuple[Matrix, float]:
        scores = x @ theta.T
        scores -= scores.max(axis=1, keepdims=True)
        exponents = np.exp(scores)
        total = exponents.sum(axis=1, keepdims=True)
        misfit = balance @ (np.log(total[:, 0]) - (scores * truth).sum(axis=1))
        return exponents / total, float(misfit + 0.5 * (penalty * theta**2).sum())

    theta = np.zeros((many, width))
    shares, loss = shares_and_loss(theta)
    for _ in range(MAX_NEWTON_STEPS):
        gradient = ((shares - truth) * balance[:, None]).T @ x + penalty * theta
        hessian = np.zeros((many, width, many, width))
        for a in range(many):
            for b in range(a, many):
                curvature = balance * shares[:, a] * (float(a == b) - shares[:, b])
                block = (x * curvature[:, None]).T @ x
                hessian[a, :, b, :] = block
                hessian[b, :, a, :] = block.T
        flat = hessian.reshape(many * width, -1)
        flat[np.diag_indices(many * width)] += np.tile(penalty, many)
        step = np.linalg.solve(flat, gradient.ravel()).reshape(many, width)
        scale = 1.0
        shares, reached = shares_and_loss(theta - step)
        while reached > loss and scale > SMALLEST_STEP:
            scale /= 2.0
            shares, reached = shares_and_loss(theta - scale * step)
        theta = theta - scale * step
        if loss - reached < CONVERGED:
            break
        loss = reached
    return theta[:, :-1], theta[:, -1]


def suspicions(model: DiagnosisModel, windows: Windows) -> Matrix:
    """1 - P(healthy) of every window."""
    terms = baseline_terms(windows.points, windows.motions)
    inputs = rectified(
        np.clip((windows.signals - terms @ model.baseline) / model.scatter, -12.0, 12.0)
    )
    scores = inputs @ model.weights.T + model.bias
    scores -= scores.max(axis=1, keepdims=True)
    exponents = np.exp(scores)
    healthy = exponents[:, model.labels.index(HEALTHY)] / exponents.sum(axis=1)
    return np.asarray(1.0 - healthy)


def with_threshold(model: DiagnosisModel, unseen: Windows) -> DiagnosisModel:
    """The model with its caution set: how much it takes to call a unit faulty.

    The lowest threshold no healthy stretch of the unseen episodes gets past, and half of the
    distance that is left to certainty as a margin: the episodes are few, and an operator
    forgives a late warning sooner than a false one. The threshold is then folded into the
    bias of "healthy", so that a finding means "more likely than not": 50 %.
    """
    healthy = unseen.labels == HEALTHY
    level = suspicions(model, unseen)

    def alarms(threshold: float) -> bool:
        for owner in np.unique(unseen.episode[healthy]):
            run = 0
            for above in level[healthy & (unseen.episode == owner)] > threshold:
                run = run + 1 if above else 0
                if run >= model.persistence:
                    return True
        return False

    lowest = next((float(t) for t in THRESHOLDS if not alarms(float(t))), float(THRESHOLDS[-1]))
    margin = 1.0 - (1.0 - lowest) / 2.0
    bias = model.bias.copy()
    bias[model.labels.index(HEALTHY)] += np.log(margin / (1.0 - margin))
    return replace(model, bias=bias, threshold=0.5)


def named(model: DiagnosisModel, day: str) -> DiagnosisModel:
    """The model with a version of its own: the day and a digest of its numbers."""
    digest = hashlib.sha256(json.dumps(model.to_json(), sort_keys=True).encode()).hexdigest()
    return replace(model, version=f"{day}-{digest[:8]}")
