"""The model: what a healthy unit does at this load, and what each fault does to it.

It has two small parts, both plain enough to read.

The *baseline* knows the healthy value of every signal at an operating point, a second-order
polynomial fitted to healthy running. What is left is divided by its healthy scatter, so a
deviation of 5 means five times the usual scatter.

The *signatures* say how much each deviation speaks for each fault: a softmax over the
deviations above and below zero, taken apart, because a drift may go either way. Weights can
be read off, so every diagnosis comes with the signals that led to it.

The numbers live in `model.json`, written by the training job (`train-diagnosis`) and
committed with its report. The service needs nothing but NumPy to use them.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Self

import numpy as np

from insight.signals import OPERATING_POINT, SIGNAL_NAMES, Matrix
from insight.windows import MOTION, Window

HEALTHY = "healthy"
FORMAT = 1
# A deviation beyond this says "far off" and no more; without a limit one absurd reading
# would drown every other signal.
MAX_DEVIATION = 12.0
# Scales that bring the operating point and its motion to the order of one.
_POINT_SCALES = {"steam_load": 1.0, "pressure": 1.0, "backpressure": 1.0, "steam_temp": 20.0}
_MOTION_SCALES = {
    "steam_load": 0.05,
    "pressure": 0.02,
    "steam_temp": 5.0,
    "power": 0.05,
    "fuel": 0.05,
    "level": 0.1,
}
POINT_SCALE = np.array([_POINT_SCALES[name] for name in OPERATING_POINT])
MOTION_SCALE = np.array([_MOTION_SCALES[name] for name in MOTION])


class ModelError(ValueError):
    """The model file does not fit this code."""


def baseline_terms(point: Matrix, motion: Matrix) -> Matrix:
    """1, the scaled inputs and their products: the terms of the healthy baseline."""
    inputs = np.concatenate([point / POINT_SCALE, motion / MOTION_SCALE], axis=-1)
    first, second = np.triu_indices(inputs.shape[-1])
    ones = np.ones((*inputs.shape[:-1], 1))
    return np.concatenate([ones, inputs, inputs[..., first] * inputs[..., second]], axis=-1)


def rectified(deviations: Matrix) -> Matrix:
    """The part of every deviation above zero, then the part below it."""
    return np.concatenate([np.maximum(deviations, 0.0), np.maximum(-deviations, 0.0)], axis=-1)


@dataclass(frozen=True)
class Judgement:
    """What the model makes of one window."""

    probabilities: Mapping[str, float]
    #: Every signal's deviation from the healthy baseline, in healthy standard deviations.
    deviations: Mapping[str, float]

    @property
    def suspicion(self) -> float:
        """How sure the model is that something is wrong, 0..1."""
        return 1.0 - self.probabilities[HEALTHY]


@dataclass(frozen=True)
class DiagnosisModel:
    """The trained numbers and how to apply them."""

    version: str
    labels: tuple[str, ...]
    baseline: Matrix  # [terms, signals]
    scatter: Matrix  # [signals]
    weights: Matrix  # [labels, 2 x signals]
    bias: Matrix  # [labels]
    #: Lowest and highest operating point the training runs visited.
    point_low: Matrix
    point_high: Matrix
    #: Suspicion above this, `persistence` windows in a row, is a finding.
    threshold: float
    persistence: int
    #: How the model did in its test on unseen episodes, as the training job wrote it.
    scorecard: Mapping[str, float] = field(default_factory=dict)

    @property
    def card(self) -> dict[str, Any]:
        """What a reader of a diagnosis should know about the model behind it."""
        return {"version": self.version, **self.scorecard}

    def deviations(self, window: Window) -> Matrix:
        expected = baseline_terms(window.point, window.motion) @ self.baseline
        return np.clip((window.signals - expected) / self.scatter, -MAX_DEVIATION, MAX_DEVIATION)

    def knows(self, window: Window) -> bool:
        """Whether the unit runs where the training runs did."""
        return bool(
            np.all(window.point >= self.point_low) and np.all(window.point <= self.point_high)
        )

    def judge(self, window: Window) -> Judgement:
        deviations = self.deviations(window)
        scores = self.weights @ rectified(deviations) + self.bias
        exponents = np.exp(scores - scores.max())
        probabilities = exponents / exponents.sum()
        return Judgement(
            probabilities=dict(zip(self.labels, map(float, probabilities), strict=True)),
            deviations=dict(zip(SIGNAL_NAMES, map(float, deviations), strict=True)),
        )

    def support(self, label: str, deviations: Mapping[str, float]) -> dict[str, float]:
        """How much each signal speaks for `label` rather than for a healthy unit."""
        row = self.weights[self.labels.index(label)] - self.weights[self.labels.index(HEALTHY)]
        above, below = np.split(row, 2)
        return {
            name: float(
                above[i] * max(deviations[name], 0.0) + below[i] * max(-deviations[name], 0.0)
            )
            for i, name in enumerate(SIGNAL_NAMES)
        }

    # ─── The file ────────────────────────────────────────────────────────────

    def to_json(self) -> dict[str, Any]:
        def rounded(values: Matrix) -> Any:
            return np.vectorize(lambda x: float(f"{x:.6g}"))(values).tolist()

        return {
            "format": FORMAT,
            "version": self.version,
            "signals": list(SIGNAL_NAMES),
            "operating_point": list(OPERATING_POINT),
            "motion": list(MOTION),
            "labels": list(self.labels),
            "threshold": self.threshold,
            "persistence": self.persistence,
            "point_low": rounded(self.point_low),
            "point_high": rounded(self.point_high),
            "scatter": rounded(self.scatter),
            "bias": rounded(self.bias),
            "weights": rounded(self.weights),
            "baseline": rounded(self.baseline),
        }

    @classmethod
    def from_json(cls, document: Mapping[str, Any]) -> Self:
        if document.get("format") != FORMAT:
            raise ModelError(f"model format {document.get('format')!r}, this code reads {FORMAT}")
        for name, known in (
            ("signals", SIGNAL_NAMES),
            ("operating_point", OPERATING_POINT),
            ("motion", MOTION),
        ):
            if tuple(document[name]) != known:
                raise ModelError(f"the model was trained on other {name}; run train-diagnosis")

        def numbers(name: str) -> Matrix:
            return np.asarray(document[name], dtype=np.float64)

        labels = tuple(map(str, document["labels"]))
        model = cls(
            version=str(document["version"]),
            labels=labels,
            baseline=numbers("baseline"),
            scatter=numbers("scatter"),
            weights=numbers("weights"),
            bias=numbers("bias"),
            point_low=numbers("point_low"),
            point_high=numbers("point_high"),
            threshold=float(document["threshold"]),
            persistence=int(document["persistence"]),
            scorecard=dict(document.get("scorecard", {})),
        )
        if HEALTHY not in labels or model.weights.shape != (len(labels), 2 * len(SIGNAL_NAMES)):
            raise ModelError("the model's labels and weights do not fit together")
        return model

    @classmethod
    def load(cls, path: Path | None = None) -> Self:
        """The model in `path`, or the one that ships with the service."""
        if path is None:
            text = resources.files("insight").joinpath("model.json").read_text(encoding="utf-8")
        else:
            text = path.read_text(encoding="utf-8")
        return cls.from_json(json.loads(text))
