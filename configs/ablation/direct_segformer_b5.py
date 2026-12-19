log_config = dict(
    interval=50, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = 'checkpoints/b5_stage1_from_stage2swa.pth'
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = True
optimizer = dict(
    type='AdamW',
    lr=0.0001,
    weight_decay=0.01,
    paramwise_cfg=dict(custom_keys=dict(backbone=dict(lr_mult=0.0))))
optimizer_config = dict()
lr_config = dict(
    policy='poly',
    warmup='linear',
    warmup_iters=1500,
    warmup_ratio=1e-06,
    power=1.0,
    min_lr=0.0,
    by_epoch=False)
runner = dict(type='IterBasedRunner', max_iters=80000)
checkpoint_config = dict(by_epoch=False, interval=5000, max_keep_ckpts=3)
evaluation = dict(interval=80001, metric='mIoU')
norm_cfg = dict(type='SyncBN', requires_grad=True)
find_unused_parameters = False
model = dict(
    type='MultiTaskEncoderDecoder',
    pretrained=None,
    backbone=dict(type='mit_b5', pretrained=None, style='pytorch'),
    decode_head=dict(
        type='SegformerHead',
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        feature_strides=[4, 8, 16, 32],
        channels=128,
        dropout_ratio=0.1,
        num_classes=10,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        decoder_params=dict(embed_dim=768),
        loss_decode=[
            dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.0),
            dict(type='DiceLoss', loss_weight=0.0)
        ]),
    damage_head=dict(
        type='SegformerHead',
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        feature_strides=[4, 8, 16, 32],
        channels=128,
        dropout_ratio=0.1,
        num_classes=2,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        decoder_params=dict(embed_dim=768),
        loss_decode=[
            dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
            dict(type='DiceLoss', loss_weight=0.5)
        ]),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))
dataset_type = 'SeRMCore10DamageMapDataset'
data_root = 'data/MVLaneMonitorDataset_core10_roi/'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
crop_size = (320, 640)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='LoadMultiTaskAnnotations', damage_remap=dict({
            255: 1,
            128: 255
        })),
    dict(type='Resize', img_scale=(1280, 320), ratio_range=(0.5, 2.0)),
    dict(type='RandomCrop', crop_size=(320, 640), cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(
        type='Normalize',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
    dict(type='Pad', size=(320, 640), pad_val=0, seg_pad_val=255),
    dict(type='MultiTaskFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg', 'gt_damage_seg'])
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(1280, 320),
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='Pad', size_divisor=32),
            dict(type='RandomFlip'),
            dict(
                type='Normalize',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img'])
        ])
]
data = dict(
    samples_per_gpu=4,
    workers_per_gpu=4,
    train=dict(
        type='RepeatDataset',
        times=4,
        dataset=dict(
            type='SeRMCore10DamageMapDataset',
            data_root='data/MVLaneMonitorDataset_core10_roi/',
            img_dir='image/train/cam0',
            ann_dir='label/train/cam0',
            damage_ann_dir='label_damage/train/cam0',
            img_suffix='.png',
            seg_map_suffix='.png',
            split='train_split_1611.txt',
            pipeline=[
                dict(type='LoadImageFromFile'),
                dict(
                    type='LoadMultiTaskAnnotations',
                    damage_remap=dict({
                        255: 1,
                        128: 255
                    })),
                dict(
                    type='Resize',
                    img_scale=(1280, 320),
                    ratio_range=(0.5, 2.0)),
                dict(
                    type='RandomCrop',
                    crop_size=(320, 640),
                    cat_max_ratio=0.75),
                dict(type='RandomFlip', prob=0.5),
                dict(type='PhotoMetricDistortion'),
                dict(
                    type='Normalize',
                    mean=[123.675, 116.28, 103.53],
                    std=[58.395, 57.12, 57.375],
                    to_rgb=True),
                dict(type='Pad', size=(320, 640), pad_val=0, seg_pad_val=255),
                dict(type='MultiTaskFormatBundle'),
                dict(
                    type='Collect',
                    keys=['img', 'gt_semantic_seg', 'gt_damage_seg'])
            ])),
    val=dict(
        type='SeRMCore10DamageMapDataset',
        data_root='data/MVLaneMonitorDataset_core10_roi/',
        img_dir='image/val/cam0',
        ann_dir='label/val/cam0',
        damage_ann_dir='label_damage/val/cam0',
        img_suffix='.png',
        seg_map_suffix='.png',
        split='val_split_100.txt',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(1280, 320),
                flip=False,
                transforms=[
                    dict(type='Resize', keep_ratio=True),
                    dict(type='Pad', size_divisor=32),
                    dict(type='RandomFlip'),
                    dict(
                        type='Normalize',
                        mean=[123.675, 116.28, 103.53],
                        std=[58.395, 57.12, 57.375],
                        to_rgb=True),
                    dict(type='ImageToTensor', keys=['img']),
                    dict(type='Collect', keys=['img'])
                ])
        ]),
    test=dict(
        type='SeRMCore10DamageMapDataset',
        data_root='data/MVLaneMonitorDataset_core10_roi/',
        img_dir='image/val/cam0',
        ann_dir='label/val/cam0',
        damage_ann_dir='label_damage/val/cam0',
        img_suffix='.png',
        seg_map_suffix='.png',
        split=None,
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(1280, 320),
                flip=False,
                transforms=[
                    dict(type='Resize', keep_ratio=True),
                    dict(type='Pad', size_divisor=32),
                    dict(type='RandomFlip'),
                    dict(
                        type='Normalize',
                        mean=[123.675, 116.28, 103.53],
                        std=[58.395, 57.12, 57.375],
                        to_rgb=True),
                    dict(type='ImageToTensor', keys=['img']),
                    dict(type='Collect', keys=['img'])
                ])
        ]))
work_dir = 'work_dirs/direct_segformer_b5'
img_norm = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
