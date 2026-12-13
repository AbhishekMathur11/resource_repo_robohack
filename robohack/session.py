"""Run one cell after the Isaac Sim app is already up."""

from __future__ import annotations

from robohack.load import load_cell
from robohack.physics import make_simulation_cfg
from robohack.scene import build_scene
from robohack.tasks import SCORES
from robohack.tasks.base import StationDemo


def run_cell(simulation_app, args) -> None:
    from isaaclab.sim import SimulationContext

    bundle = load_cell(args.cell)
    cell = bundle["cell"]
    notes = cell.get("notes")
    if notes:
        print(f"[robohack] {cell.get('title', args.cell)}")
        print(notes.strip())
    sim = SimulationContext(make_simulation_cfg(bundle["physics"], bundle["materials"], args.device))
    camera = cell["camera"]
    sim.set_camera_view(tuple(camera["eye"]), tuple(camera["target"]))
    scene, handle = build_scene(bundle, args.num_envs, args.env_spacing)
    sim.reset()
    demo = StationDemo(scene, handle, SCORES[args.cell])
    sim_dt = sim.get_physics_dt()
    decimation = int(bundle["physics"]["decimation"])
    render_every = max(1, int(getattr(sim.cfg, "render_interval", 1)))
    render_hz = 1.0 / (sim_dt * render_every)
    print(
        f"[robohack] {args.cell}: dt={sim_dt:.5f}s  decimation={decimation}  "
        f"viewport={render_hz:.0f}Hz  envs={args.num_envs}. Close the window to stop."
    )
    print("[robohack] The first frames compile shaders. If the desktop says the window is not responding, choose Wait.")
    # Put the tool and the hand on the flange before the first command.
    demo.startup()
    scene.write_data_to_sim()
    sim.step(render=True)
    scene.update(sim_dt)
    step = 0
    physics_steps = 0
    while simulation_app.is_running():
        demo.control(sim_dt * decimation)
        for _ in range(decimation):
            demo.apply(sim_dt)
            scene.write_data_to_sim()
            physics_steps += 1
            # Kit draws inside sim.step. Drawing every solver tick is what freezes the window.
            draw = physics_steps == 1 or physics_steps % render_every == 0
            sim.step(render=draw)
            scene.update(sim_dt)
        step += 1
        if args.steps and step >= args.steps:
            break
    phase = None if demo.phase_index < 0 else demo.phases[demo.phase_index]
    print(f"[robohack] final {demo.score_fn(demo.report(phase))}")
