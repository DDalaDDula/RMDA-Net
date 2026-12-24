"""SeRM Core 9-class dataset for road marking damage assessment.

9 classes (ID 0~8):
  0: background, 1: arrow, 2: slow_down, 3: crosswalk, 4: white_line,
  5: yellow_line, 6: blue_line, 7: texts, 8: others

Arrow class merges directional arrows (NOT slow_down):
  go_ahead, turn_right/left, no_straight,
  no_right/left_turn, ahead_right/left, bidirectional,
  u_turn, left_uturn

slow_down (◇ diamond) is a separate class.
White_line merges: white_single + stop_line

Labels: grayscale PNG, pixel value = class ID (0~8).
Split files contain full filenames WITH .png extension.
"""

import mmcv
from mmcv.utils import print_log

from mmseg.utils import get_root_logger
from .builder import DATASETS
from .custom import CustomDataset

SERM_CORE9_CLASSES = (
    'background',    # 0
    'arrow',         # 1
    'slow_down',     # 2  (◇ diamond marking)
    'crosswalk',     # 3
    'white_line',    # 4  (white_single + stop_line)
    'yellow_line',   # 5
    'blue_line',     # 6
    'texts',         # 7
    'others',        # 8
)

SERM_CORE9_PALETTE = [
    [0, 0, 0],          # 0  background
    [255, 0, 0],        # 1  arrow (red)
    [0, 200, 100],      # 2  slow_down (green)
    [255, 128, 0],      # 3  crosswalk (orange)
    [200, 200, 200],    # 4  white_line (light gray)
    [255, 200, 0],      # 5  yellow_line (gold)
    [128, 128, 255],    # 6  blue_line (light blue)
    [100, 100, 255],    # 7  texts (periwinkle)
    [180, 180, 180],    # 8  others (medium gray)
]


@DATASETS.register_module()
class SeRMCore9Dataset(CustomDataset):
    """SeRM Core dataset with 9 road marking classes.

    Split files contain full filenames (with .png extension).
    """

    CLASSES = SERM_CORE9_CLASSES
    PALETTE = SERM_CORE9_PALETTE

    def __init__(self,
                 img_suffix='.png',
                 seg_map_suffix='.png',
                 reduce_zero_label=False,
                 **kwargs):
        super(SeRMCore9Dataset, self).__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            reduce_zero_label=reduce_zero_label,
            **kwargs)

    def load_annotations(self, img_dir, img_suffix, ann_dir, seg_map_suffix,
                         split):
        img_infos = []
        if split is not None:
            lines = mmcv.list_from_file(
                split, file_client_args=self.file_client_args)
            for line in lines:
                fname = line.strip()
                img_info = dict(filename=fname)
                if ann_dir is not None:
                    img_info['ann'] = dict(seg_map=fname)
                img_infos.append(img_info)
        else:
            for img in self.file_client.list_dir_or_file(
                    dir_path=img_dir,
                    list_dir=False,
                    suffix=img_suffix,
                    recursive=True):
                img_info = dict(filename=img)
                if ann_dir is not None:
                    img_info['ann'] = dict(seg_map=img)
                img_infos.append(img_info)
            img_infos = sorted(img_infos, key=lambda x: x['filename'])

        print_log(f'Loaded {len(img_infos)} images', logger=get_root_logger())
        return img_infos
