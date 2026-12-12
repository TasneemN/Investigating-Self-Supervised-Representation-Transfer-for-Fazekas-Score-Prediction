from monai.transforms import (
    Compose, LoadImaged, ScaleIntensityd, RandRotate90d,
    RandSpatialCropd, RandCoarseDropoutd, ToTensord,
    ConcatItemsd, CopyItemsd, SpatialPadd,
)

# TRAIN
train_transforms = Compose([
    # 1) Load T1, FLAIR, mask
    LoadImaged(keys=["t1", "flair", "mask"], ensure_channel_first=True),

    # 2) Intensity scaling on both modalities
    ScaleIntensityd(keys=["t1", "flair"], minv=0.0, maxv=1.0),

    # 3) Shared spatial augmentations
    RandRotate90d(keys=["t1", "flair", "mask"], prob=0.5),
    SpatialPadd(keys=["t1", "flair", "mask"], spatial_size=(256, 256, 256)),
    RandSpatialCropd(keys=["t1", "flair", "mask"], roi_size=(192, 192, 192)),

    # 4) Build 2-channel image [2, H, W, D]
    ConcatItemsd(keys=["t1", "flair"], name="img", dim=0),

    # 5) Ground truth = clean copy of img (before masking)
    CopyItemsd(keys=["img"], times=1, names=["groundtruth"]),

    # 6) Masked input: apply dropout ONLY to img
    RandCoarseDropoutd(
        keys=["img"],
        holes=12,
        spatial_size=(32, 32, 32),
        fill_value=0,
        prob=1.0,
    ),

    # 7) To tensor
    ToTensord(keys=["img", "groundtruth", "mask"]),
])

# VAL
val_transforms = Compose([
    LoadImaged(keys=["t1", "flair", "mask"], ensure_channel_first=True),
    ScaleIntensityd(keys=["t1", "flair"], minv=0.0, maxv=1.0),
    RandRotate90d(keys=["t1", "flair", "mask"], prob=0.5),
    SpatialPadd(keys=["t1", "flair", "mask"], spatial_size=(256, 256, 256)),
    RandSpatialCropd(keys=["t1", "flair", "mask"], roi_size=(192, 192, 192)),
    ConcatItemsd(keys=["t1", "flair"], name="img", dim=0),
    CopyItemsd(keys=["img"], times=1, names=["groundtruth"]),
    RandCoarseDropoutd(
        keys=["img"],
        holes=12,
        spatial_size=(32, 32, 32),
        fill_value=0,
        prob=1.0,
    ),
    ToTensord(keys=["img", "groundtruth", "mask"]),
])

# TEST (no rotation/crop unless you want them)
test_transforms = Compose([
    LoadImaged(keys=["t1", "flair", "mask"], ensure_channel_first=True),
    ScaleIntensityd(keys=["t1", "flair"], minv=0.0, maxv=1.0),
    ConcatItemsd(keys=["t1", "flair"], name="img", dim=0),
    CopyItemsd(keys=["img"], times=1, names=["groundtruth"]),
    RandCoarseDropoutd(
        keys=["img"],
        holes=12,
        spatial_size=(32, 32, 32),
        fill_value=0,
        prob=1.0,
    ),
    ToTensord(keys=["img", "groundtruth", "mask"]),
])
