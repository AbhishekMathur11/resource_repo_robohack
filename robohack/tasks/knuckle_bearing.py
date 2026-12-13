"""Corner-module cell: press a wheel bearing into a knuckle bore, then drive three M12 bolts."""

CELL = "knuckle_bearing"


def score(report: dict) -> dict:
    bearing = report["bearing"]
    bolts = [report["bolt_a"], report["bolt_b"], report["bolt_c"]]
    bearing_seated = bool(bearing["seated"]) or float(bearing["depth_m"]) >= float(bearing.get("goal_depth_m", 0.024))
    bolts_seated = [
        bool(bolt["seated"]) or float(bolt["turns"]) >= float(bolt.get("goal_turns", 8.0)) - 0.25 for bolt in bolts
    ]
    return {
        "bearing_seated": bearing_seated,
        "bolts_seated": bolts_seated,
        "success": bearing_seated and all(bolts_seated),
    }
