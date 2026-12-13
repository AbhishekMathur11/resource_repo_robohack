"""Firewall harness cell: mate a sealed 12-pin connector, then slide the wedge lock."""

CELL = "deutsch_connector"


def score(report: dict) -> dict:
    connector = report["connector"]
    wedge = report["wedge"]
    mated = bool(connector["seated"]) or float(connector["depth_m"]) >= float(connector.get("goal_depth_m", 0.014))
    locked = bool(wedge["seated"]) or float(wedge["travel_m"]) >= float(wedge.get("goal_travel_m", 0.008)) - 1.0e-4
    return {
        "connector_mated": mated,
        "wedge_locked": locked,
        "success": mated and locked,
    }
