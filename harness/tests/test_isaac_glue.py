"""Isaac-free checks for the Isaac cell glue and the teammate's score functions."""

from robohack.tasks import SCORES

from enpire_aspire.envs.isaac_cell import run_program_cycle, score_to_verification


class FakeDemo:
    def __init__(self, phases):
        self.phases = phases
        self.phase_index = -1
        self.phase_time = 0.0
        self.resets = 0

    def tick(self, dt):
        self.phase_time += dt
        if self.phase_index < 0:
            self.phase_index, self.phase_time = 0, 0.0
            return
        if self.phase_time >= self.phases[self.phase_index]["seconds"]:
            if self.phase_index + 1 < len(self.phases):
                self.phase_index, self.phase_time = self.phase_index + 1, 0.0
            else:
                self.resets += 1  # StationDemo would score and reset here
                self.phase_index = -1

    def report(self, phase):
        return {"phase": None if phase is None else phase["name"]}


def test_cycle_stops_before_the_demo_resets_itself():
    demo = FakeDemo([{"name": "a", "seconds": 0.5}, {"name": "b", "seconds": 0.5}])
    report, ticks = run_program_cycle(demo, lambda: demo.tick(0.1), 0.1, max_ticks=1000)
    assert report["phase"] == "b" and demo.resets == 0 and ticks < 20


def test_cycle_times_out():
    demo = FakeDemo([{"name": "a", "seconds": 100.0}])
    report, ticks = run_program_cycle(demo, lambda: demo.tick(0.1), 0.1, max_ticks=5)
    assert report["timed_out"] and ticks == 5


def test_gpu_score_maps_to_verification():
    report = {
        "card": {"seated": True, "depth_m": 0.012, "turns": 0, "goal_depth_m": 0.012},
        "m3": {"seated": False, "depth_m": 0.0, "turns": 4.0, "goal_turns": 12},
    }
    result = score_to_verification(SCORES["gpu_pcie_screw"](report))
    assert not result.success
    assert result.metrics["failure_mode"] == "screw_seated_failed"
    assert result.score == 0.5


def test_knuckle_bolt_lists_are_flattened():
    bolt = {"seated": True, "turns": 8, "goal_turns": 8}
    report = {
        "bearing": {"seated": True, "depth_m": 0.024},
        "bolt_a": bolt,
        "bolt_b": bolt,
        "bolt_c": {**bolt, "seated": False, "turns": 1},
    }
    result = score_to_verification(SCORES["knuckle_bearing"](report))
    assert result.metrics["bolts_seated[2]"] is False
    assert result.metrics["failure_mode"] == "bolts_seated[2]_failed"
