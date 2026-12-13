"""Seeded multi-trial evaluation, Wilson intervals, Fisher's exact test, and a markdown report."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from enpire_aspire.runner import TrialRecord, run_trial


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Two-sided p-value for the 2x2 table [[a, b], [c, d]]."""
    row1, row2, col1 = a + b, c + d, a + c
    n = row1 + row2

    def prob(x: int) -> float:
        return math.comb(row1, x) * math.comb(row2, col1 - x) / math.comb(n, col1)

    observed = prob(a)
    low, high = max(0, col1 - row2), min(row1, col1)
    return min(1.0, sum(p for x in range(low, high + 1) if (p := prob(x)) <= observed * (1 + 1e-9)))


@dataclass
class EvalSummary:
    policy: str
    task: str
    n: int
    successes: int
    rate: float
    ci_low: float
    ci_high: float
    mean_score: float | None
    mean_elapsed_s: float
    failure_modes: dict[str, int]
    seeds: list[int | None]
    trials: list[dict[str, Any]] = field(default_factory=list)

    def compact(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("trials")
        return data


def summarize(records: Sequence[TrialRecord], *, task: str) -> EvalSummary:
    n = len(records)
    wins = sum(r.success for r in records)
    low, high = wilson(wins, n)
    scores = [r.score for r in records if r.score is not None]
    failures = Counter(r.failure_mode for r in records if not r.success)
    return EvalSummary(
        policy=records[0].policy if records else "?",
        task=task,
        n=n,
        successes=wins,
        rate=wins / n if n else 0.0,
        ci_low=low,
        ci_high=high,
        mean_score=sum(scores) / len(scores) if scores else None,
        mean_elapsed_s=sum(r.elapsed_s for r in records) / n if n else 0.0,
        failure_modes=dict(failures.most_common()),
        seeds=[r.seed for r in records],
        trials=[asdict(r) for r in records],
    )


def evaluate(
    env,
    policy,
    *,
    task: str,
    seeds: Sequence[int],
    max_steps: int,
    out_dir: str | Path | None = None,
    policy_name: str | None = None,
    on_trial: Callable[[TrialRecord], None] | None = None,
) -> EvalSummary:
    records = []
    for seed in seeds:
        run_dir = Path(out_dir) / f"seed_{seed}" if out_dir else None
        record = run_trial(
            env, policy, seed=seed, max_steps=max_steps, run_dir=run_dir, policy_name=policy_name
        )
        records.append(record)
        if on_trial:
            on_trial(record)
    summary = summarize(records, task=task)
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "summary.json").write_text(json.dumps(asdict(summary), indent=2, default=str) + "\n")
    return summary


def compare_markdown(summaries: Sequence[EvalSummary]) -> str:
    lines = [
        "| policy | success | rate | 95% CI | mean score | top failure modes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for s in summaries:
        modes = ", ".join(f"{k} {v}" for k, v in list(s.failure_modes.items())[:3]) or "-"
        score = f"{s.mean_score:.2f}" if s.mean_score is not None else "-"
        ci = f"{s.ci_low:.0%} to {s.ci_high:.0%}"
        lines.append(f"| `{s.policy}` | {s.successes}/{s.n} | {s.rate:.0%} | {ci} | {score} | {modes} |")
    if len(summaries) >= 2:
        base = summaries[0]
        lines.append("")
        for other in summaries[1:]:
            p = fisher_exact(
                other.successes, other.n - other.successes, base.successes, base.n - base.successes
            )
            lines.append(
                f"- `{other.policy}` vs `{base.policy}`: {other.rate - base.rate:+.0%}, Fisher p = {p:.3g}"
            )
    return "\n".join(lines) + "\n"
