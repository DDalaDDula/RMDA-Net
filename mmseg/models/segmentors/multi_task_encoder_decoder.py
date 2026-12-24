import torch
import torch.nn.functional as F

from mmseg.core import add_prefix
from mmseg.ops import resize
from .. import builder
from ..builder import SEGMENTORS
from .encoder_decoder import EncoderDecoder


@SEGMENTORS.register_module()
class MultiTaskEncoderDecoder(EncoderDecoder):
    """Shared encoder with two decode heads (RMDA-Net).

    ``decode_head`` predicts the intended marking and ``damage_head`` the painted
    marking (or, for direct supervision, the damage map).

    Args:
        backbone (dict): Config of backbone.
        decode_head (dict): Config of the intended-marking head.
        damage_head (dict): Config of the painted-marking head.
        neck (dict, optional): Config of neck.
        auxiliary_head (dict | list[dict], optional): Config of auxiliary head.
        train_cfg (dict, optional): Training config.
        test_cfg (dict, optional): Testing config.
        pretrained (str, optional): Path to pretrained weights.
        init_cfg (dict, optional): Init config.
        damage_detach (bool): Stop the gradient of the painted head at the
            encoder features. Default: True.
    """

    def __init__(self,
                 backbone,
                 decode_head,
                 damage_head,
                 neck=None,
                 auxiliary_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 init_cfg=None,
                 damage_detach=True):
        super(MultiTaskEncoderDecoder, self).__init__(
            backbone=backbone,
            decode_head=decode_head,
            neck=neck,
            auxiliary_head=auxiliary_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            pretrained=pretrained,
            init_cfg=init_cfg)
        self.damage_head = builder.build_head(damage_head)
        self.damage_detach = damage_detach

    def forward_train(self, img, img_metas, gt_semantic_seg,
                      gt_damage_seg=None):
        """Forward function for training.

        Args:
            img (Tensor): Input images.
            img_metas (list[dict]): Image meta info.
            gt_semantic_seg (Tensor): Intended-marking label.
            gt_damage_seg (Tensor, optional): Painted-marking target.

        Returns:
            dict[str, Tensor]: Loss components from all heads.
        """
        x = self.extract_feat(img)
        losses = dict()

        # intended-marking head
        loss_decode = self._decode_head_forward_train(
            x, img_metas, gt_semantic_seg)
        losses.update(loss_decode)

        # painted head
        if gt_damage_seg is not None:
            if self.damage_detach:
                x_in = [f.detach() for f in x] if isinstance(x, (tuple, list)) else x.detach()
            else:
                x_in = x
            loss_damage = self.damage_head.forward_train(
                x_in, img_metas, gt_damage_seg, self.train_cfg)
            losses.update(add_prefix(loss_damage, 'damage'))

        # auxiliary head on the intended-marking label
        if self.with_auxiliary_head:
            loss_aux = self._auxiliary_head_forward_train(
                x, img_metas, gt_semantic_seg)
            losses.update(loss_aux)

        return losses

    def encode_decode_damage(self, img, img_metas):
        """Encode images and decode the painted-marking map."""
        x = self.extract_feat(img)
        damage_out = self.damage_head.forward_test(
            x, img_metas, self.test_cfg)
        damage_out = resize(
            input=damage_out,
            size=img.shape[2:],
            mode='bilinear',
            align_corners=self.align_corners)
        return damage_out

    def whole_inference_damage(self, img, img_meta, rescale):
        """Painted-marking inference on the whole image."""
        damage_logit = self.encode_decode_damage(img, img_meta)
        if rescale:
            if torch.onnx.is_in_onnx_export():
                size = img.shape[2:]
            else:
                resize_shape = img_meta[0]['img_shape'][:2]
                damage_logit = damage_logit[
                    :, :, :resize_shape[0], :resize_shape[1]]
                size = img_meta[0]['ori_shape'][:2]
            damage_logit = resize(
                damage_logit,
                size=size,
                mode='bilinear',
                align_corners=self.align_corners,
                warning=False)
        return damage_logit

    def inference_damage(self, img, img_meta, rescale):
        """Painted-marking inference (whole mode only)."""
        damage_logit = self.whole_inference_damage(img, img_meta, rescale)
        output = F.softmax(damage_logit, dim=1)
        flip = img_meta[0]['flip']
        if flip:
            flip_direction = img_meta[0]['flip_direction']
            if flip_direction == 'horizontal':
                output = output.flip(dims=(3, ))
            elif flip_direction == 'vertical':
                output = output.flip(dims=(2, ))
        return output

    def simple_test(self, img, img_meta, rescale=True):
        """Return the predictions of both heads.

        Returns:
            list[dict]: 'lane' (intended-marking class map) and 'painted'
                (painted-marking map) per image.
        """
        seg_logit = self.inference(img, img_meta, rescale)
        if self.out_channels == 1:
            seg_pred = (seg_logit >
                        self.decode_head.threshold).to(seg_logit).squeeze(1)
        else:
            seg_pred = seg_logit.argmax(dim=1)
        seg_pred = seg_pred.cpu().numpy()

        damage_logit = self.inference_damage(img, img_meta, rescale)
        damage_pred = damage_logit.argmax(dim=1)
        damage_pred = damage_pred.cpu().numpy()

        results = []
        for lane, painted in zip(seg_pred, damage_pred):
            results.append(dict(lane=lane, painted=painted))
        return results
