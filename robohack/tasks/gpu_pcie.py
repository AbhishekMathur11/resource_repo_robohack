"""GPU final-assembly cell: seat a card in a vertical PCIe nest, then drive an M3."""

CELL = "gpu_pcie_screw"


def score(report: dict) -> dict:
    card = report["card"]
    screw = report["m3"]
    card_seated = bool(card["seated"]) or float(card["depth_m"]) >= float(card.get("goal_depth_m", 0.012))
    screw_seated = bool(screw["seated"]) or float(screw["turns"]) >= float(screw.get("goal_turns", 10.0)) - 0.25
    return {
        "card_seated": card_seated,
        "screw_seated": screw_seated,
        "success": card_seated and screw_seated,
    }
