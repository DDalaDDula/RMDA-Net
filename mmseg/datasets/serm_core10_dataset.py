"""SeRM Core 10-class dataset for road marking segmentation.

10 classes (ID 0~9):
  0: background, 1: arrow, 2: slow_down, 3: crosswalk,
  4: white_line, 5: yellow_line, 6: blue_line, 7: texts,
  8: speed_bump, 9: others

Extends Core9 with speed_bump(8) added, others moved to 9.
"""

from .builder import DATASETS
from .serm_core9_dataset import SeRMCore9Dataset

SERM_CORE10_CLASSES = (
    'background',    # 0
    'arrow',         # 1
    'slow_down',     # 2
    'crosswalk',     # 3
    'white_line',    # 4
    'yellow_line',   # 5
    'blue_line',     # 6
    'texts',         # 7
    'speed_bump',    # 8
    'others',        # 9  (was 8 in Core9)
)

SERM_CORE10_PALETTE = [
    [0, 0, 0],          # 0  background
    [255, 0, 0],        # 1  arrow
    [0, 200, 100],      # 2  slow_down
    [255, 128, 0],      # 3  crosswalk
    [200, 200, 200],    # 4  white_line
    [255, 200, 0],      # 5  yellow_line
    [128, 128, 255],    # 6  blue_line
    [100, 100, 255],    # 7  texts
    [0, 200, 200],      # 8  speed_bump (cyan)
    [180, 180, 180],    # 9  others
]


@DATASETS.register_module()
class SeRMCore10Dataset(SeRMCore9Dataset):
    """SeRM Core dataset with 10 road marking classes."""

    CLASSES = SERM_CORE10_CLASSES
    PALETTE = SERM_CORE10_PALETTE
