"""The figures of a trained model, as a table for people, kept inside the page about it."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from insight.advice import advise
from insight.model import DiagnosisModel

START = "<!-- results: written by train-diagnosis, do not edit -->"
END = "<!-- end of results -->"


def _seconds(value: float | None) -> str:
    return "—" if value is None else f"{value:.0f} s"


def table(card: Mapping[str, Any]) -> str:
    """One row per fault: found, named, how soon, against the PLC's alarms."""
    lines = [
        "| Fault | Found | Median delay | Named right at first | Five minutes later | PLC alarm | Its median delay |",
        "| - | - | - | - | - | - | - |",
    ]
    for kind in card["kinds"]:
        n, found = kind["episodes"], kind["found"]
        lines.append(
            f"| {advise(kind['label']).title} | {found} of {n} "
            f"| {_seconds(kind['median_delay_s'])} "
            f"| {kind['named_at_first']} of {found} | {kind['named']} of {found} "
            f"| {kind['plc_alarms']} of {n} | {_seconds(kind['median_plc_delay_s'])} |"
        )
    return "\n".join(lines)


def confusion(card: Mapping[str, Any]) -> str:
    """Which faults were called by another name at first."""
    mixed = [
        f"{advise(kind['label']).title.lower()} for "
        + " or ".join(advise(name).title.lower() for name in kind["taken_for"])
        for kind in card["kinds"]
        if kind["taken_for"]
    ]
    return (
        f"Taken for something else at first: {'; '.join(mixed)}."
        if mixed
        else "No fault was misnamed."
    )


def results(model: DiagnosisModel, card: Mapping[str, Any], sizes: Mapping[str, int]) -> str:
    """The generated part of the page."""
    points = [
        (
            f"**{card['found']} of {card['episodes']} faults found**, half of them within "
            f"{_seconds(card['median_delay_s'])} of plant time."
        ),
        (
            f"**{card['named_at_first']} of {card['found']} named right** half a minute after the "
            f"finding came up, **{card['named']}** five minutes after it."
        ),
        (
            f"**{card['false_alarms']} false alarms in {card['healthy_hours']} hours** of healthy "
            "running: starts, load changes, new targets and work by hand included."
        ),
        (
            f"In {card['earlier_than_plc']} of {card['episodes']} episodes the finding came before "
            "the first alarm of the PLC, or the PLC raised none at all."
        ),
        f"After a repair the finding was gone in {_seconds(card['median_all_clear_s'])} (median).",
    ]
    return "\n\n".join(
        [
            START,
            (
                f"Model `{model.version}`, fitted on {sizes['fit']} episodes, its caution set on "
                f"{sizes['tune']} others, tested on {sizes['test']} it had never seen."
            ),
            "\n".join(f"- {point}" for point in points),
            table(card),
            confusion(card),
            END,
        ]
    )


def write(
    page: Path, model: DiagnosisModel, card: Mapping[str, Any], sizes: Mapping[str, int]
) -> None:
    """Replace the generated part of the page and leave the rest as people wrote it."""
    text = page.read_text(encoding="utf-8")
    before, _, rest = text.partition(START)
    _, _, after = rest.partition(END)
    if not rest or END not in text:
        raise ValueError(f"{page} has no place for the results")
    page.write_text(before + results(model, card, sizes) + after, encoding="utf-8", newline="\n")
