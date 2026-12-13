"""`ea` command line."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from enpire_aspire.tasks import TaskSpec, harness_dir, list_tasks, load_task, repo_root


def _run_dir(args, label: str) -> Path:
    if args.out:
        return Path(args.out)
    return harness_dir() / "runs" / f"{time.strftime('%Y%m%dT%H%M%S')}_{label}"


def _build_env(task: TaskSpec, args):
    from enpire_aspire.envs import make_env

    overrides = {}
    if task.env == "isaac_cell":
        from enpire_aspire.envs.isaac_cell import launch_app

        overrides["simulation_app"] = launch_app(headless=not args.gui, device=args.device)
        overrides["device"] = args.device
    if task.env in {"blupe_yam", "so101"}:
        from enpire_aspire.verify import make_verifier

        overrides["confirm_motion"] = args.confirm_motion
        overrides["verifier"] = make_verifier(task, args.verifier)
    return make_env(task, **overrides)


def _engagements(task: TaskSpec) -> set[str] | None:
    if task.env == "mock_cell":
        return {task.env_args.get("engagement", "card")}
    if task.env == "isaac_cell":
        import yaml

        cell = yaml.safe_load(
            (repo_root() / "configs" / "cells" / f"{task.env_args['cell']}.yaml").read_text()
        )
        return set((cell.get("engagement") or {}).keys())
    return None


def cmd_tasks(args) -> int:
    for name in list_tasks():
        task = load_task(name)
        print(f"{name:20s} {task.env:11s} {task.instruction}")
    return 0


def cmd_eval(args) -> int:
    from enpire_aspire.evaluate import compare_markdown, evaluate
    from enpire_aspire.policies import make_policy

    task = load_task(args.task)
    seeds = (
        [args.seed_base + i for i in range(args.trials)]
        if args.seed_base is not None
        else task.seeds(args.trials)
    )
    out = _run_dir(args, f"eval_{task.name}")
    env = _build_env(task, args)
    summaries = []
    try:
        for spec in args.policy:
            policy = make_policy(spec, task)
            label = spec.replace("/", "_").replace(":", "_")
            summary = evaluate(
                env,
                policy,
                task=task.name,
                seeds=seeds,
                max_steps=task.max_steps,
                out_dir=out / label,
                policy_name=spec,
                on_trial=lambda r: print(f"  seed {r.seed}: {'ok' if r.success else r.failure_mode}"),
            )
            summaries.append(summary)
            policy.close()
    finally:
        env.close()
    report = compare_markdown(summaries)
    (out / "report.md").write_text(f"# {task.name}\n\nSeeds {seeds[0]}..{seeds[-1]}\n\n{report}")
    print(report)
    print(f"[ea] wrote {out}")
    if args.min_rate is not None and any(s.rate < args.min_rate for s in summaries):
        print(f"[ea] success rate below --min-rate {args.min_rate:.0%}")
        return 1
    return 0


def cmd_skills(args) -> int:
    from enpire_aspire.skills import SkillLibrary

    library = SkillLibrary(harness_dir() / "skills")
    if args.action == "seed":
        task = load_task(args.task)
        cell = args.cell or task.env_args.get("cell")
        if not cell:
            raise SystemExit("--cell is required for tasks without env_args.cell")
        print(library.seed_from_cell(task.name, cell, repo_root()))
        return 0
    if args.action == "show":
        print(json.dumps(library.meta(args.task, library.resolve(args.task, args.version)), indent=2))
        return 0
    tasks = [args.task] if args.task else sorted(p.name for p in library.root.iterdir() if p.is_dir())
    for name in tasks:
        best = library.best(name) if library.versions(name) else "-"
        for version in library.versions(name):
            meta = library.meta(name, version)
            rate = meta["evals"][-1]["rate"] if meta.get("evals") else None
            mark = "*" if version == best else " "
            rate_text = f"{rate:.0%}" if rate is not None else "-"
            status = meta.get("status", "?")
            print(f"{mark} {name}/{version:5s} {status:10s} {rate_text:>5s}  {meta.get('hypothesis', '')}")
    return 0


def _make_proposer(spec: str, hypothesis: str | None):
    from enpire_aspire.proposer import ClaudeProposer, FileProposer

    if spec == "claude":
        return ClaudeProposer()
    if spec.startswith("claude:"):
        return ClaudeProposer(model=spec.removeprefix("claude:"))
    if spec.startswith("file:"):
        if not hypothesis:
            raise SystemExit("--hypothesis is required with a file: proposer")
        return FileProposer(spec.removeprefix("file:"), hypothesis)
    raise SystemExit(f"unknown proposer '{spec}'")


def cmd_research(args) -> int:
    from enpire_aspire.research import Gate, run_research
    from enpire_aspire.skills import SkillLibrary

    task = load_task(args.task)
    library = SkillLibrary(harness_dir() / "skills")
    env = _build_env(task, args)
    try:
        result = run_research(
            task,
            env,
            _make_proposer(args.proposer, args.hypothesis),
            library,
            repo=repo_root(),
            out_dir=_run_dir(args, f"research_{task.name}"),
            iterations=args.iterations,
            trials=args.trials,
            gate=Gate(min_gain=args.min_gain, alpha=args.alpha),
            engagements=_engagements(task),
        )
    finally:
        env.close()
    holdout = result["holdout"]
    print(
        f"[ea] best {task.name}/{result['best_version']}: holdout {holdout['successes']}/{holdout['n']} "
        f"({holdout['rate']:.0%}, 95% CI {holdout['ci_low']:.0%} to {holdout['ci_high']:.0%})"
    )
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    from enpire_aspire.serve import create_app, load_backend

    uvicorn.run(
        create_app(load_backend(args.backend), robot_id=args.robot_id), host=args.host, port=args.port
    )
    return 0


def cmd_export(args) -> int:
    from enpire_aspire.dataset import export

    print(export([Path(p) for p in args.runs], Path(args.out), success_only=not args.all))
    return 0


def cmd_contract(args) -> int:
    from enpire_aspire.research import contract_hash

    task = load_task(args.task)
    print(json.dumps(contract_hash(task.contract_files, repo_root()), indent=2))
    return 0


def cmd_blupe(args) -> int:
    from enpire_aspire.envs.blupe_yam import DEFAULT_BASE_URL, probe

    saved = probe(args.base_url or DEFAULT_BASE_URL, args.robot_id, args.out)
    for path, value in saved.items():
        print(f"{path}: {value.get('status', value.get('error'))}")
    return 0


def cmd_teleop(args) -> int:
    from enpire_aspire.teleop.config import load_rig, make_follower, make_leader
    from enpire_aspire.teleop.session import TeleopConfig, calibrate, run_teleop

    rig = load_rig(args.rig)
    retarget = rig.load_retarget()
    leader, follower = make_leader(rig), make_follower(rig)
    try:
        if args.action == "calibrate":
            residuals = calibrate(leader, follower, retarget, poses=args.poses)
            for joint, rms in residuals.items():
                note = "kept old map (joint barely moved)" if rms != rms else f"rms {rms:.2f} deg"
                print(f"  {joint:28s} {note}")
            print(f"[ea] wrote {retarget.save(rig.retarget_path())}")
            return 0
        if args.action == "record" and not retarget.calibrated and not args.allow_uncalibrated:
            raise SystemExit(
                "retarget map is not calibrated; run `ea teleop calibrate` (or --allow-uncalibrated)"
            )
        dry_run = args.action == "check"
        verifier = None
        if args.action == "record":
            from enpire_aspire.verify.human import HumanVerifier

            verifier = HumanVerifier(load_task(args.task))
        out = _run_dir(args, f"teleop_{args.task}")
        for episode in range(1 if dry_run else args.episodes):
            if not dry_run:
                input(
                    f"[ea] episode {episode + 1}/{args.episodes}: reset the scene, then press Enter to start "
                )
            try:
                record = run_teleop(
                    leader,
                    follower,
                    retarget,
                    seconds=args.seconds,
                    out_dir=out / f"episode_{episode:03d}",
                    task=args.task,
                    config=TeleopConfig(hz=rig.hz),
                    dry_run=dry_run,
                    verifier=verifier,
                )
            except KeyboardInterrupt:
                print("[ea] stopped")
                break
            outcome = f"success={record.success} ({record.failure_mode})"
            print(f"[ea] {record.run_dir}: {record.steps} ticks, {outcome}")
        print(f"[ea] wrote {out}")
    finally:
        leader.close()
        follower.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ea", description="ENPIRE/ASPIRE harness for the robohack cells and the YAM."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def env_flags(p):
        p.add_argument("--out", help="output folder (default harness/runs/<time>_<label>)")
        p.add_argument("--device", default="cuda:0", help="Isaac Lab device")
        p.add_argument("--gui", action="store_true", help="show the Isaac Sim window")
        p.add_argument("--confirm-motion", action="store_true", help="allow real YAM motion")
        p.add_argument(
            "--verifier", choices=["claude_judge", "human", "env"], help="override the task verifier"
        )

    p = sub.add_parser("tasks", help="list tasks")
    p.set_defaults(func=cmd_tasks)

    p = sub.add_parser("eval", help="evaluate one or more policies on the same seeds")
    p.add_argument("--task", required=True)
    p.add_argument(
        "--policy", action="append", required=True, help="repeat to compare; see policies/__init__.py"
    )
    p.add_argument("--trials", type=int)
    p.add_argument("--seed-base", type=int)
    p.add_argument("--min-rate", type=float, help="exit 1 if any policy is below this success rate")
    env_flags(p)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("skills", help="skill library")
    p.add_argument("action", choices=["list", "seed", "show"])
    p.add_argument("--task")
    p.add_argument("--cell")
    p.add_argument("--version", default="best")
    p.set_defaults(func=cmd_skills)

    p = sub.add_parser("research", help="ENPIRE improvement loop on a phase-program task")
    p.add_argument("--task", required=True)
    p.add_argument("--proposer", default="claude", help="claude | claude:<model> | file:<program.yaml>")
    p.add_argument("--hypothesis")
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--trials", type=int)
    p.add_argument("--min-gain", type=float, default=0.10)
    p.add_argument("--alpha", type=float, default=0.05)
    env_flags(p)
    p.set_defaults(func=cmd_research)

    p = sub.add_parser("serve", help="BluPe-compatible /act server")
    p.add_argument("--backend", default="hold")
    p.add_argument("--robot-id", default="yam-1")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("export", help="recorded chunk episodes to a fine-tuning dataset")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--all", action="store_true", help="include failed episodes")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("contract", help="print the contract file hashes for a task")
    p.add_argument("--task", required=True)
    p.set_defaults(func=cmd_contract)

    p = sub.add_parser("teleop", help="YAM leaders -> SO-101 followers")
    p.add_argument("action", choices=["check", "calibrate", "record"], help="check = dry run, nothing moves")
    p.add_argument("--rig", default="harness/teleop/rig.yaml")
    p.add_argument("--task", default="bimanual_fastener")
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--poses", type=int, default=8, help="calibration poses")
    p.add_argument("--allow-uncalibrated", action="store_true")
    p.add_argument("--out")
    p.set_defaults(func=cmd_teleop)

    p = sub.add_parser("blupe", help="BluPe utilities")
    p.add_argument("action", choices=["probe"])
    p.add_argument("--base-url")
    p.add_argument("--robot-id")
    p.add_argument("--out", default="blupe_probe")
    p.set_defaults(func=cmd_blupe)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
