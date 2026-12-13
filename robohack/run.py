"""Entry point. Launches Isaac Sim, then builds the requested cell."""

from __future__ import annotations

_INSTALL_HINT = """
Isaac Lab is not importable in this Python.

Install it into its own environment (this repo does not vendor Isaac Sim or Isaac Lab),
then install this package into that same environment:

  conda create -n env_isaaclab python=3.11 -y
  conda activate env_isaaclab
  pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
  pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
  git clone https://github.com/isaac-sim/IsaacLab.git
  cd IsaacLab && ./isaaclab.sh --install

  cd /path/to/resource_repo_robohack
  pip install -e .

Full steps are in the README. Robot USDs resolve through Isaac Lab after that install.
"""


def main(argv: list[str] | None = None) -> None:
    import argparse

    from robohack.load import list_cells

    parser = argparse.ArgumentParser(description="Run a robohack industrial assembly cell.")
    parser.add_argument("--cell", choices=list_cells(), help="Station to build.")
    parser.add_argument("--list", action="store_true", help="Print cell names and exit.")
    parser.add_argument("--num-envs", type=int, default=1, dest="num_envs")
    parser.add_argument("--env-spacing", type=float, default=3.0, dest="env_spacing")
    parser.add_argument("--steps", type=int, default=0, help="Control steps before exit. 0 runs until the window closes.")
    try:
        from isaaclab.app import AppLauncher
    except ImportError:
        print(_INSTALL_HINT.strip())
        raise SystemExit(1) from None

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(argv)
    if args.list:
        for name in list_cells():
            print(name)
        return
    if not args.cell:
        parser.error("--cell is required. Use --list to see names.")

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    try:
        from robohack.session import run_cell

        run_cell(simulation_app, args)
    except Exception:
        # Kit's fast shutdown calls os._exit inside close(), which would hide this.
        import traceback

        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
