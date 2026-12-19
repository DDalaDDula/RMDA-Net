log_config = dict(
    interval=50, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
dist_params = dict(backend='nccl')
log_level = 'INFO'
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = True
optimizer = dict(
    type='AdamW',
    lr=6e-05,
    weight_decay=0.01,
    paramwise_cfg=dict(
        custom_keys=dict(norm=dict(decay_mult=0.0), head=dict(lr_mult=10.0))))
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
checkpoint_config = dict(
    by_epoch=False, interval=5000, max_keep_ckpts=3, save_optimizer=False)
evaluation = dict(interval=80001, metric='mIoU')
norm_cfg = dict(type='SyncBN', requires_grad=True)
find_unused_parameters = False
model = dict(
    type='MultiTaskEncoderDecoder',
    pretrained=None,
    backbone=dict(
        type='ResNetV1c',
        depth=101,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        dilations=(1, 1, 2, 4),
        strides=(1, 2, 1, 1),
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        norm_eval=False,
        style='pytorch',
        contract_dilation=True),
    decode_head=dict(
        type='DepthwiseSeparableASPPHead',
        in_channels=2048,
        in_index=3,
        channels=512,
        dilations=(1, 12, 24, 36),
        c1_in_channels=256,
        c1_channels=48,
        dropout_ratio=0.1,
        num_classes=2,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    damage_head=dict(
        type='DepthwiseSeparableASPPHead',
        in_channels=2048,
        in_index=3,
        channels=512,
        dilations=(1, 12, 24, 36),
        c1_in_channels=256,
        c1_channels=48,
        dropout_ratio=0.1,
        num_classes=2,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))
dataset_type = 'SeRMCore8DamageMapDataset'
data_root = 'data/lmda_crops_v3_core10_scv/'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
crop_size = (256, 256)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadMultiTaskAnnotations', damage_remap=None),
    dict(type='Resize', img_scale=(256, 256), ratio_range=(0.85, 1.15)),
    dict(type='RandomCrop', crop_size=(256, 256), cat_max_ratio=0.95),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(
        type='Normalize',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
    dict(type='Pad', size=(256, 256), pad_val=0, seg_pad_val=255),
    dict(type='MultiTaskFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg', 'gt_damage_seg'])
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(256, 256),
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
    samples_per_gpu=8,
    workers_per_gpu=4,
    train=dict(
        type='RepeatDataset',
        times=4,
        dataset=dict(
            type='SeRMCore10DamageMapDataset',
            data_root='data/lmda_crops_v3_core10_scv/',
            img_dir='all/image',
            ann_dir='all/lane_binary',
            damage_ann_dir='all/painted',
            img_suffix='.png',
            seg_map_suffix='.png',
            split='scvB_train_crops.txt',
            pipeline=[
                dict(type='LoadImageFromFile'),
                dict(type='LoadMultiTaskAnnotations', damage_remap=None),
                dict(
                    type='Resize',
                    img_scale=(256, 256),
                    ratio_range=(0.85, 1.15)),
                dict(
                    type='RandomCrop',
                    crop_size=(256, 256),
                    cat_max_ratio=0.95),
                dict(type='RandomFlip', prob=0.5),
                dict(type='PhotoMetricDistortion'),
                dict(
                    type='Normalize',
                    mean=[123.675, 116.28, 103.53],
                    std=[58.395, 57.12, 57.375],
                    to_rgb=True),
                dict(type='Pad', size=(256, 256), pad_val=0, seg_pad_val=255),
                dict(type='MultiTaskFormatBundle'),
                dict(
                    type='Collect',
                    keys=['img', 'gt_semantic_seg', 'gt_damage_seg'])
            ])),
    val=dict(
        type='SeRMCore10DamageMapDataset',
        data_root='data/lmda_crops_v3_core10_scv/',
        img_dir='all/image',
        ann_dir='all/lane_binary',
        damage_ann_dir='all/painted',
        img_suffix='.png',
        seg_map_suffix='.png',
        split='scvB_val100_crops.txt',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(256, 256),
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
        data_root='data/lmda_crops_v3_core10_scv/',
        img_dir='all/image',
        ann_dir='all/lane_binary',
        damage_ann_dir='all/painted',
        img_suffix='.png',
        seg_map_suffix='.png',
        split='scvB_val100_crops.txt',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(256, 256),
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
work_dir = 'work_dirs/cv_lmda_r101_foldB'
load_from = 'work_dirs/serm_r101/iter_160000.pth'
