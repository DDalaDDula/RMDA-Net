log_config = dict(
    interval=50, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = 'work_dirs/cv_stage1_r101_foldC/latest.pth'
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
    warmup_iters=500,
    warmup_ratio=1e-06,
    power=0.9,
    min_lr=1e-05,
    by_epoch=False)
runner = dict(type='IterBasedRunner', max_iters=80000)
checkpoint_config = dict(
    by_epoch=False, interval=5000, max_keep_ckpts=3, save_optimizer=False)
evaluation = dict(interval=80001, metric='mIoU')
norm_cfg = dict(type='SyncBN', requires_grad=True)
find_unused_parameters = False
model = dict(
    type='MultiTaskEncoderDecoder',
    damage_detach=True,
    pretrained='pretrained/deeplabv3plus_r50-d8_512x1024.pth',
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
        num_classes=10,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        loss_decode=[
            dict(
                type='CrossEntropyLoss',
                use_sigmoid=False,
                loss_weight=1.0,
                class_weight=[
                    0.3, 1.8, 2.2, 1.5, 1.0, 2.0, 2.5, 2.0, 1.5, 1.0
                ]),
            dict(type='DiceLoss', loss_weight=0.5)
        ],
        sampler=dict(type='OHEMPixelSampler', thresh=0.7, min_kept=100000)),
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
        loss_decode=[
            dict(
                type='CrossEntropyLoss',
                use_sigmoid=False,
                loss_weight=1.0,
                class_weight=[0.5, 2.5]),
            dict(type='DiceLoss', loss_weight=0.5)
        ],
        sampler=dict(type='OHEMPixelSampler', thresh=0.7, min_kept=10000)),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'),
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=1024,
        in_index=2,
        channels=256,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        num_classes=10,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=0.4,
            class_weight=[0.3, 1.8, 2.2, 1.5, 1.0, 2.0, 2.5, 2.0, 1.5, 1.0])))
dataset_type = 'SeRMCore10DamageMapDataset'
data_root = 'data/MVLaneMonitorDataset_core10_scv/'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
crop_size = (320, 640)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadMultiTaskAnnotations', damage_remap={255: 0}),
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
    workers_per_gpu=2,
    train=dict(
        type='RepeatDataset',
        times=4,
        dataset=dict(
            type='SeRMCore10DamageMapDataset',
            data_root='data/MVLaneMonitorDataset_core10_scv/',
            img_dir='image/all/cam0',
            ann_dir='label/all/cam0',
            damage_ann_dir='painted_label/all/cam0',
            img_suffix='.png',
            seg_map_suffix='.png',
            split='scvC_train.txt',
            pipeline=[
                dict(type='LoadImageFromFile'),
                dict(type='LoadMultiTaskAnnotations', damage_remap={255: 0}),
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
        data_root='data/MVLaneMonitorDataset_core10_scv/',
        img_dir='image/all/cam0',
        ann_dir='label/all/cam0',
        damage_ann_dir='painted_label/all/cam0',
        img_suffix='.png',
        seg_map_suffix='.png',
        split='scvC_val100.txt',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(1280, 320),
                flip=False,
                transforms=[
                    dict(type='Resize', keep_ratio=True),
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
        data_root='data/MVLaneMonitorDataset_core10_scv/',
        img_dir='image/all/cam0',
        ann_dir='label/all/cam0',
        damage_ann_dir='painted_label/all/cam0',
        img_suffix='.png',
        seg_map_suffix='.png',
        split='scvC_test.txt',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(1280, 320),
                flip=False,
                transforms=[
                    dict(type='Resize', keep_ratio=True),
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
work_dir = 'work_dirs/cv_stage2_r101_foldC'
img_norm = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
CLASS_W_INTENDED = [0.3, 1.8, 2.2, 1.5, 1.0, 2.0, 2.5, 2.0, 1.5, 1.0]
CLASS_W_DAMAGE = [0.5, 2.5]
