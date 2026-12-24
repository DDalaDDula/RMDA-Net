"""Dataset with two annotations per image: the intended-marking label (``ann_dir``)
and the painted-marking target (``damage_ann_dir``), stored under the same file name.
Damage is the intended marking minus the predicted painted marking (set difference).
"""

import os.path as osp
from collections import OrderedDict

import mmcv
import numpy as np
from mmcv.utils import print_log
from prettytable import PrettyTable
from PIL import Image

from mmseg.core import intersect_and_union, pre_eval_to_metrics
from mmseg.utils import get_root_logger
from .builder import DATASETS
from .custom import CustomDataset


@DATASETS.register_module()
class MultiTaskDataset(CustomDataset):
    """Base dataset of the two-head models.

    Args:
        damage_ann_dir (str): Directory of the painted-marking targets.
        img_suffix (str): Suffix of image files. Default: '.jpg'.
        seg_map_suffix (str): Suffix of annotation files. Default: '.png'.
        **kwargs: Other arguments for CustomDataset.
    """

    CLASSES = ('road', 'road_marking', 'lane', 'other')
    PALETTE = [[128, 64, 128], [255, 255, 0], [255, 255, 255], [0, 0, 0]]

    PAINTED_CLASSES = ('background', 'painted')
    PAINTED_PALETTE = [[0, 0, 0], [0, 255, 0]]

    def __init__(self,
                 damage_ann_dir=None,
                 img_suffix='.jpg',
                 seg_map_suffix='.png',
                 reduce_zero_label=False,
                 **kwargs):
        self.damage_ann_dir = damage_ann_dir
        super(MultiTaskDataset, self).__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            reduce_zero_label=reduce_zero_label,
            **kwargs)

        # Join data_root to damage_ann_dir if needed
        if self.data_root is not None and self.damage_ann_dir is not None:
            if not osp.isabs(self.damage_ann_dir):
                self.damage_ann_dir = osp.join(
                    self.data_root, self.damage_ann_dir)

    def load_annotations(self, img_dir, img_suffix, ann_dir, seg_map_suffix,
                         split):
        """Load annotations and add damage_seg_map path."""
        img_infos = super().load_annotations(
            img_dir, img_suffix, ann_dir, seg_map_suffix, split)

        # the painted-marking target has the same file name as the label
        for info in img_infos:
            if 'ann' in info:
                info['ann']['damage_seg_map'] = info['ann']['seg_map']

        return img_infos

    def pre_pipeline(self, results):
        """Prepare results dict with damage_seg_prefix."""
        super().pre_pipeline(results)
        results['damage_seg_prefix'] = self.damage_ann_dir

    def evaluate(self, results, metric='mIoU', logger=None, **kwargs):
        """Evaluate the intended-marking head and the painted head.

        results: list of dicts with 'lane' and 'painted' maps, or list of arrays
        (intended-marking head only).
        """
        if isinstance(metric, str):
            metric = [metric]

        eval_results = {}

        if len(results) > 0 and isinstance(results[0], dict):
            lane_preds = [r['lane'] for r in results]
            painted_preds = [r['painted'] for r in results]

            lane_eval = self._evaluate_task(
                lane_preds, self.ann_dir, metric,
                self.CLASSES, logger, prefix='lane')
            eval_results.update(lane_eval)

            if self.damage_ann_dir is not None:
                painted_eval = self._evaluate_task(
                    painted_preds, self.damage_ann_dir, metric,
                    self.PAINTED_CLASSES, logger, prefix='painted')
                eval_results.update(painted_eval)

        else:
            return super().evaluate(results, metric, logger, **kwargs)

        return eval_results

    def _evaluate_task(self, preds, gt_dir, metrics, class_names, logger,
                       prefix=''):
        """Evaluate a single task against its GT directory."""
        num_classes = len(class_names)
        eval_results = {}

        pre_eval_results = []
        for idx, pred in enumerate(preds):
            # Load GT
            ann_info = self.get_ann_info(idx)
            seg_map_name = ann_info['seg_map']
            gt_path = osp.join(gt_dir, seg_map_name)
            gt = np.array(Image.open(gt_path)).astype(np.uint8)

            pre_eval_results.append(
                intersect_and_union(
                    pred, gt, num_classes, self.ignore_index,
                    label_map=dict(),
                    reduce_zero_label=self.reduce_zero_label))

        ret_metrics = pre_eval_to_metrics(pre_eval_results, metrics)

        # Summary table
        ret_metrics_summary = OrderedDict({
            ret_metric: np.round(np.nanmean(ret_metric_value) * 100, 2)
            for ret_metric, ret_metric_value in ret_metrics.items()
        })

        # Per-class table (exclude aAcc which is a scalar, not per-class)
        ret_metrics_class = OrderedDict()
        for ret_metric, ret_metric_value in ret_metrics.items():
            if ret_metric == 'aAcc':
                continue
            ret_metrics_class[ret_metric] = np.round(
                ret_metric_value * 100, 2)
        ret_metrics_class.update({'Class': class_names})
        ret_metrics_class.move_to_end('Class', last=False)

        # Print
        print_log(f'\n===== {prefix.upper()} Segmentation =====', logger)

        class_table_data = PrettyTable()
        for key, val in ret_metrics_class.items():
            class_table_data.add_column(key, val)
        print_log('\n' + class_table_data.get_string(), logger=logger)

        summary_table_data = PrettyTable()
        for key, val in ret_metrics_summary.items():
            if key == 'aAcc':
                summary_table_data.add_column(key, [val])
            else:
                summary_table_data.add_column('m' + key, [val])
        print_log('\n' + summary_table_data.get_string(), logger=logger)

        # Store metrics with prefix
        for key, value in ret_metrics_summary.items():
            if key == 'aAcc':
                eval_results[f'{prefix}.{key}'] = value / 100.0
            else:
                eval_results[f'{prefix}.m{key}'] = value / 100.0

        return eval_results
