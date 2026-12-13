# robohack
Link: https://docs.google.com/document/d/1n3iEMx398p_JCCdlMZB5GRFSNkcXgmX3yH0cEzi8KaI/edit?usp=sharing
Three contact-rich industrial stations for an Isaac Lab hackathon. This repository is the scenes, the YAML, and a short open-loop demo. Isaac Sim and Isaac Lab stay in their own install.

| Cell | Station | Robot |
| --- | --- | --- |
| `gpu_pcie_screw` | Vertical PCIe nest, card insertion, M3 blow-feed and drive | Franka Panda, hex bit on the hand |
| `knuckle_bearing` | Tombstone knuckle, horizontal bearing press, three M12 flange bolts | UR10e, right-angle socket |
| `deutsch_connector` | Firewall header, 25° keyway, sealed nose, wedge lock | UR10e, Shadow Hand on a 45 mm adapter |

Parts are sized in the cell YAML. Slots, bores, and fastener holes are generated from those sizes. Screws are compound rigid bodies (shank plus head), not a thread mesh.

## Layout

```
configs/physics.yaml          shared PhysX settings
configs/materials.yaml        friction pairs
configs/fixtures/             cell shell (posts, rails)
configs/robots/               which Isaac Lab robot, gains, tool
configs/cells/                one station each
robohack/                     loader, scene builder, demo
```

`python -m robohack.check` validates the YAML and writes `assets/generated/*.usda` without starting the simulator.

## Install Isaac Lab

Use a separate environment. These commands follow the [Isaac Lab 2.3 quickstart](https://docs.nvidia.com/isaaclab/2.3/getting-started/quickstart-guide.html) (Isaac Sim 5.1, Python 3.11). A newer Isaac Lab works too: the scene builder accepts both `SimulationCfg.physx` and `SimulationCfg.physics`.

Ubuntu 22.04, an NVIDIA GPU with 16 GB or more, and a current production driver.

```bash
conda create -n env_isaaclab python=3.11 -y
conda activate env_isaaclab
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install --upgrade pip
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
```

The first `isaacsim` launch asks you to accept NVIDIA's Omniverse EULA.

```bash
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
./isaaclab.sh --install
```

Confirm that install with Isaac Lab's empty-scene tutorial, then install this package into the same environment:

```bash
conda activate env_isaaclab
cd /path/to/resource_repo_robohack
pip install -e .
python -m robohack.check
```

Robot USDs come from Isaac Lab's asset paths (`ISAACLAB_NUCLEUS_DIR` / `ISAAC_NUCLEUS_DIR` inside `isaaclab_assets`). Nothing in this repo points at a local Isaac Lab checkout. If the UR10e USD is absent, the loader falls back to the UR10 asset.

## Run

```bash
python -m robohack --list
python -m robohack --cell gpu_pcie_screw
python -m robohack --cell knuckle_bearing
python -m robohack --cell deutsch_connector
```

Headless and the usual Isaac Lab launcher flags pass through:

```bash
python -m robohack --cell gpu_pcie_screw --headless --steps 400
```

`--steps` counts control ticks (60 Hz). `0` runs until the window closes. The demo loops.

## What the demo is doing

Each cell plays the phases in its YAML. When a geometric Jacobian is available the arm tracks `ee_pos` / `ee_quat` with damped least-squares IK. Otherwise it interpolates `preset` in `arm_joint_order`.

Contact model, all of it configured in the cell file:

- **Carry.** Inside `capture_m` of the tool tip (or the hand root), the part is pose-servoed to the tool. That stands in for a vacuum pick or a friction grasp. Releasing the phase makes the part dynamic again. If it has crossed `seated_depth_m` along `seat_axis`, the pose locks.
- **Screw.** After the carry, `drive` switches on a pitch constraint: `turns * pitch_m` along `hole_axis`, only while the tip stays inside `bit_seat_m`. The head and shank still collide with the aperture. Twelve M3 turns at 0.50 mm is 6 mm. Eight M12 turns at 1.50 mm is 12 mm.
- **Slide.** The wedge is latched to the connector, then `slide` moves it `travel_m` along `axis`.
- **Hand mount.** The Shadow base is written onto `wrist_3_link` every substep. Finger targets are the `hand:` map on the phase.

Arms are gravity-compensated (`disable_gravity: true`), which is how these cobots hold a pose. The card, bearing, bolts, housing, and wedge are not.

Physics defaults are in `configs/physics.yaml`: TGS, CCD, 16 to 64 position iterations, bounce threshold 0.2 m/s, depenetration capped per body (0.6 to 1.0 m/s on the parts, 5 m/s on the arms). The knuckle cell raises the iteration floor to 24. Materials use multiply combine. The connector shroud is nitrile with a compliant contact stiffness of 8000 N/m.

## Tuning

Edit the cell YAML and run again. The numbers that move a station from "reaches" to "seats" are `ee_pos`, `capture_m`, `hole_capture_m`, `contact_offset`, and the gap versus the part thickness. Tool frames are `offset_pos` / `offset_quat` in the end-effector body frame (`panda_hand` +Z toward the fingertips, `wrist_3_link` +Z out of the flange).

Success for a cycle is printed as `score`. The checks live in `robohack/tasks/` and only read insertion depth, screw turns, and wedge travel.

## Policy-improvement harness

`harness/` wraps these cells (and the Robo-house YAM) in an ENPIRE-style reset → execute → verify →
refine loop with an ASPIRE-style skill library. The cell YAML and the score functions in
`robohack/tasks/` stay fixed. The harness edits only phase programs, which it stores under
`harness/skills/`. See [harness/README.md](harness/README.md).

```bash
pip install -e . -e "./harness[dev,serve]"
ea skills seed --task gpu_pcie_screw
ea research --task gpu_pcie_screw --iterations 5 --trials 20
```
