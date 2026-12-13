# ENPIRE + ASPIRE harness

A policy-improvement harness for the robohack cells and the Robo-house YAM. It follows
[ENPIRE](https://github.com/NVlabs/ENPIRE)'s loop, **reset → execute → verify → record → refine**,
and keeps what it learns in an [ASPIRE](https://github.com/NVlabs/ASPIRE)-style skill library.

| ENPIRE module | Here |
| --- | --- |
| **EN**vironment: reset and verify | `envs/`: `isaac_cell` (the three cells in `configs/cells`), `blupe_yam` (real YAM), `mock_cell` / `mock_yam` (CI) |
| **P**olicy **I**mprovement | `research.py`: propose → validate → evaluate on fixed seeds → keep or reject, with a contract lock |
| **R**ollout | `runner.py`, `evaluate.py`: seeded trials, Wilson 95% CIs, Fisher's exact test, per-trial folders |
| **E**volution | `proposer.py` (Claude, a file from a person or coding agent, or a script) and `skills.py` (versions + lessons) |

When ENPIRE is installed, `contracts.py` re-exports its `Environment`, `StepResult`, `VerificationResult`
and `Policy`, so these environments also run inside ENPIRE's own `TrialRunner`.

## Install

```bash
pip install -e . -e "./harness[dev,serve]"      # from the repo root
pip install -e "./harness[judge,blupe]"          # Claude judge/proposer and the real YAM
ea tasks
```

For the Isaac cells, install into the Isaac Lab environment from the main README.

## The two policy types

- **Phase programs** (Isaac cells, `mock_cell`). A program is a cell's `demo.phases` list. The scene,
  engagement rules, physics and `robohack.tasks` score function are the environment and stay fixed.
  `ea skills seed --task gpu_pcie_screw` copies the YAML demo in as `v0`.
- **Action chunks** (YAM). These are absolute targets in `(N, 14)` rows: left joints in rad ×6, left
  gripper, right joints in rad ×6, right gripper. Grippers run from 0 (closed) to 1 (open). This
  matches BluPe's custom end-point. `safety.py` resamples chunks to 10 Hz and scales any step over
  9° down along its own direction.

## Commands

```bash
# Compare policies on the same seeds (writes report.md, summary.json and one folder per trial)
ea eval --task mock_insert --policy skill:mock_insert/v0 --policy program:harness/examples/mock_insert_centered.yaml

# Improvement loop. The proposer is Claude by default (needs ANTHROPIC_API_KEY).
ea research --task gpu_pcie_screw --iterations 5 --trials 20
ea research --task mock_insert --proposer file:harness/examples/mock_insert_centered.yaml --hypothesis "aim at the slot centre"
ea skills list

# Real YAM through BluPe
ea blupe probe --robot-id yam-1                    # public endpoints only; checks the observation schema
ea eval --task yam_kitting --policy remote:https://<your-endpoint> --confirm-motion --trials 10

# BluPe custom end-point for a fine-tuned VLA (register the HTTPS URL in the playground)
ea serve --backend py:my_vla:make_backend --host 0.0.0.0 --port 8000
ea export --runs harness/runs --out harness/data   # successful chunk episodes, ready for fine-tuning
```

Policy specs: `skill:<task>/<version|best|latest>`, `program:<file.yaml>`, `hold`, `remote:<url>`,
`best_of_<n>:<spec>`, `py:<module>:<factory>`.

## Teleop: YAM leaders → SO-101 followers

The YAM leaders are read through ENPIRE's arm servers (`arm_server.py --mode leader`, ports 11335/11336).
The two SO-101 followers are driven through LeRobot's `BiSOFollower`. The arms have different
kinematics: the YAM has 6 joints and the SO-101 has 5. So `teleop/retarget.py` maps each SO-101 joint
from one YAM joint as `scale * yam_deg + offset` and clips it to the SO-101's limits. By default YAM
joint 5 has no SO-101 counterpart and is ignored. `ea teleop calibrate` fits the scale and offset from
poses where both arms are held the same way.

Before streaming, the follower ramps slowly to the leader's pose, and it refuses to start if that pose
is too far away. While streaming, each tick is limited to 6° per joint at 30 Hz.

```bash
pip install -e "./harness[so101,yam-leader]"
# edit harness/teleop/rig.yaml (serial ports, cameras), start ENPIRE's leader servers, then:
ea teleop check                                   # dry run: reads both sides, moves nothing
ea teleop calibrate --poses 8                     # writes harness/teleop/retarget.yaml
ea teleop record --task bimanual_fastener --episodes 20 --seconds 90
ea export --runs harness/runs --out harness/data/fastener      # successful demos -> (state, frames, next 30 commands)
ea eval --task bimanual_fastener --policy py:my_policy:make --confirm-motion
```

Each episode stores follower state, the command sent, the raw leader reading, timestamps and frames
(`episode.npz` plus `frames/`). It is labelled by the operator and tagged `operator: human`, so demos
are never counted as autonomous successes.

## Rules the loop enforces

These come from ENPIRE's auto-research contract:

- Each task lists `contract_files`: the cell YAML, physics, score functions, env and safety code. The
  loop hashes them at the start and stops with `ContractChanged` if any of them change.
- Every proposal is validated before it runs (keys, durations, unit quaternions, engagement names, and
  workspace bounds when given). Invalid proposals are logged as lessons and never executed.
- A candidate is kept only if it beats the incumbent on the same seeds: Fisher p < `--alpha`, or a
  gain of at least `--min-gain`. The final pick is then scored on separate holdout seeds.
- Failed trials are kept. `ledger.jsonl` records the hypothesis, the git commit, the contract hashes,
  the results and the decision for every iteration.
- Real motion needs `--confirm-motion`. Credentials come only from the environment (`ANTHROPIC_API_KEY`,
  `ACT_API_KEY`) and are never written to disk.

## Before using the real YAM

`blupe_yam.py` follows BluPe's published API guide. The observation and WebSocket event payloads
are parsed defensively because their exact shape isn't documented. On site, run `ea blupe probe` and
check `parse_observation` against `blupe_probe/probe.json` before you enable motion.

The Claude judge (`verify/judge.py`) handles refusals itself: it returns `judge_refused` with
`needs_human=True` instead of using the server-side fallback beta.
