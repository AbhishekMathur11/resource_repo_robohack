"""ENPIRE auto-research loop over the ASPIRE skill library.

Contract (from ENPIRE's autoresearch_instruction.md): the policy may change; the environment,
reset, verifier, safety limits, evaluation seeds and artifact schema may not. The loop hashes the
task's contract files at the start and refuses to continue if any of them change.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from enpire_aspire.evaluate import EvalSummary, evaluate, fisher_exact
from enpire_aspire.policies.phase_program import PhaseProgramPolicy
from enpire_aspire.proposer import ProposalContext, Proposer
from enpire_aspire.safety import validate_program
from enpire_aspire.skills import SkillLibrary
from enpire_aspire.tasks import TaskSpec


class ContractChanged(RuntimeError):
    pass


def contract_hash(files: list[str], root: Path) -> dict[str, str]:
    digests = {}
    for relative in sorted(files):
        path = root / relative
        if not path.exists():
            raise FileNotFoundError(f"contract file missing: {relative}")
        digests[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def _git_commit(root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


@dataclass
class Gate:
    """Keep a candidate only if it beats the incumbent on the same seeds by enough."""

    min_gain: float = 0.10
    alpha: float = 0.05

    def decide(self, incumbent: EvalSummary, candidate: EvalSummary) -> tuple[bool, float]:
        p = fisher_exact(
            candidate.successes,
            candidate.n - candidate.successes,
            incumbent.successes,
            incumbent.n - incumbent.successes,
        )
        gain = candidate.rate - incumbent.rate
        return gain > 0 and (p < self.alpha or gain >= self.min_gain), p


def _failed(summary: EvalSummary) -> list[dict[str, Any]]:
    return [
        {"seed": t["seed"], "failure_mode": t["failure_mode"], "metrics": t["metrics"]}
        for t in summary.trials
        if not t["success"]
    ]


def run_research(
    task: TaskSpec,
    env,
    proposer: Proposer,
    library: SkillLibrary,
    *,
    repo: Path,
    out_dir: Path,
    iterations: int = 3,
    trials: int | None = None,
    gate: Gate | None = None,
    engagements: set[str] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    gate = gate or Gate()
    seeds = task.seeds(trials)
    lock = contract_hash(task.contract_files, repo)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = out_dir / "ledger.jsonl"

    def write(entry: dict[str, Any]) -> None:
        entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_commit": _git_commit(repo), **entry}
        with ledger.open("a") as stream:
            stream.write(json.dumps(entry, sort_keys=True, default=str) + "\n")

    def check_lock() -> None:
        current = contract_hash(task.contract_files, repo)
        changed = [k for k in lock if current.get(k) != lock[k]]
        if changed:
            raise ContractChanged(f"contract files changed during research: {changed}")

    incumbent_version = library.best(task.name)
    incumbent_program = library.load(task.name, incumbent_version)
    incumbent = evaluate(
        env,
        PhaseProgramPolicy(incumbent_program),
        task=task.name,
        seeds=seeds,
        max_steps=task.max_steps,
        out_dir=out_dir / f"eval_{incumbent_version}",
        policy_name=f"{task.name}/{incumbent_version}",
    )
    library.record_eval(task.name, incumbent_version, {"seeds": "search", **incumbent.compact()})
    log(f"[ea] baseline {incumbent_version}: {incumbent.successes}/{incumbent.n} ({incumbent.rate:.0%})")
    write(
        {"event": "baseline", "version": incumbent_version, "contract": lock, "summary": incumbent.compact()}
    )

    for iteration in range(1, iterations + 1):
        check_lock()
        context = ProposalContext(
            task=task.name,
            instruction=task.instruction,
            program=incumbent_program,
            summary=incumbent.compact(),
            failed_trials=_failed(incumbent),
            lessons=library.lessons(task.name),
            engagements=sorted(engagements or []),
        )
        proposal = proposer.propose(context)
        errors = validate_program(proposal.program, engagements=engagements)
        if errors:
            log(f"[ea] iteration {iteration}: proposal rejected before running: {errors[:3]}")
            write(
                {
                    "event": "invalid",
                    "iteration": iteration,
                    "hypothesis": proposal.hypothesis,
                    "errors": errors,
                }
            )
            library.add_lesson(
                task.name, {"hypothesis": proposal.hypothesis, "outcome": "invalid", "errors": errors}
            )
            continue
        version = library.add(
            task.name, proposal.program, parent=incumbent_version, hypothesis=proposal.hypothesis
        )
        candidate = evaluate(
            env,
            PhaseProgramPolicy(library.load(task.name, version)),
            task=task.name,
            seeds=seeds,
            max_steps=task.max_steps,
            out_dir=out_dir / f"eval_{version}",
            policy_name=f"{task.name}/{version}",
        )
        library.record_eval(task.name, version, {"seeds": "search", **candidate.compact()})
        keep, p = gate.decide(incumbent, candidate)
        log(
            f"[ea] iteration {iteration} {version}: {candidate.successes}/{candidate.n} "
            f"({candidate.rate:.0%}) vs {incumbent.rate:.0%}, p={p:.3g} -> {'KEEP' if keep else 'reject'}"
        )
        lesson = {
            "version": version,
            "parent": incumbent_version,
            "hypothesis": proposal.hypothesis,
            "rate_before": incumbent.rate,
            "rate_after": candidate.rate,
            "outcome": "kept" if keep else "rejected",
            "failures_after": candidate.failure_modes,
        }
        library.add_lesson(task.name, lesson)
        library.set_status(task.name, version, "validated" if keep else "rejected")
        write(
            {
                "event": "iteration",
                "iteration": iteration,
                "p_value": p,
                "decision": lesson["outcome"],
                **lesson,
            }
        )
        if keep:
            incumbent_version, incumbent_program, incumbent = (
                version,
                library.load(task.name, version),
                candidate,
            )

    check_lock()
    holdout = evaluate(
        env,
        PhaseProgramPolicy(incumbent_program),
        task=task.name,
        seeds=task.holdout_seeds(trials),
        max_steps=task.max_steps,
        out_dir=out_dir / f"holdout_{incumbent_version}",
        policy_name=f"{task.name}/{incumbent_version}",
    )
    library.record_eval(task.name, incumbent_version, {"seeds": "holdout", **holdout.compact()})
    log(f"[ea] holdout {incumbent_version}: {holdout.successes}/{holdout.n} ({holdout.rate:.0%})")
    write({"event": "holdout", "version": incumbent_version, "summary": holdout.compact()})
    return {"best_version": incumbent_version, "search": incumbent.compact(), "holdout": holdout.compact()}
