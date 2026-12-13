"""Per-station success checks. These modules do not import Isaac Lab."""

from robohack.tasks.deutsch_mate import CELL as DEUTSCH_CELL
from robohack.tasks.deutsch_mate import score as deutsch_score
from robohack.tasks.gpu_pcie import CELL as GPU_CELL
from robohack.tasks.gpu_pcie import score as gpu_score
from robohack.tasks.knuckle_bearing import CELL as KNUCKLE_CELL
from robohack.tasks.knuckle_bearing import score as knuckle_score

SCORES = {
    GPU_CELL: gpu_score,
    KNUCKLE_CELL: knuckle_score,
    DEUTSCH_CELL: deutsch_score,
}
