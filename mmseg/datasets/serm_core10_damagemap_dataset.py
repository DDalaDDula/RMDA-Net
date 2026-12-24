"""Two-head dataset on the road-marking classes of SeRMCore10Dataset: the intended-marking
label and the binary painted-marking target of Eq. (2) (tools/derive_painted_target.py).
"""

from .builder import DATASETS
from .multitask_dataset import MultiTaskDataset
from .serm_core10_dataset import (SERM_CORE10_CLASSES,
                                  SERM_CORE10_PALETTE)


@DATASETS.register_module()
class SeRMCore10DamageMapDataset(MultiTaskDataset):
    """Intended-marking classes plus a binary painted-marking target."""

    CLASSES = SERM_CORE10_CLASSES
    PALETTE = SERM_CORE10_PALETTE

    PAINTED_CLASSES = ('not_painted', 'painted')
    PAINTED_PALETTE = [[0, 0, 0], [0, 255, 0]]
