from monai.transforms import (
    Compose,
    LoadImaged,
    Orientationd,
    ScaleIntensityd,
    RandRotate90d,
    RandSpatialCropd,
    SpatialPadd,
    CopyItemsd,
    RandCoarseDropoutd,
    DeleteItemsd,
    ToTensord,
)

roi = (192, 192, 192)

# -------------------------
# TRAIN (uses "age")
# Output keys (recommended):
#   t1w_gt, t2f_gt   -> clean inputs / GT for inpainting
#   t1w_inp, t2f_inp -> corrupted inputs for inpainting
#   age, mask
# -------------------------
train_transforms = Compose([
    LoadImaged(keys=["t1w", "t2f", "age", "mask"], ensure_channel_first=True),
    Orientationd(keys=["t1w", "t2f", "age", "mask"], axcodes="RAS"),
    ScaleIntensityd(keys=["t1w", "t2f"], minv=0.0, maxv=1.0),

    RandRotate90d(keys=["t1w", "t2f", "age", "mask"], prob=0.5),
    SpatialPadd(keys=["t1w", "t2f", "age", "mask"], spatial_size=(256, 256, 256)), 
    RandSpatialCropd(keys=["t1w", "t2f", "age", "mask"], roi_size=roi),

    # Create clean GT copies (after crop)
    CopyItemsd(keys=["t1w", "t2f"], names=["t1w_gt", "t2f_gt"]),

    # Create corrupted inpainting inputs
    CopyItemsd(keys=["t1w", "t2f"], names=["t1w_inp", "t2f_inp"]),

    # ADD THIS: mask used for age loss after dropout
    CopyItemsd(keys=["mask"], names=["age_loss_mask"]),

    RandCoarseDropoutd(
        keys=["t1w_inp", "t2f_inp", "age_loss_mask"],
        holes=12,
        spatial_size=(32, 32, 32),
        fill_value=0,
        prob=1.0,
    ),
    # Drop redundant originals so t1w != t1w_gt confusion is gone
    DeleteItemsd(keys=["t1w", "t2f"]),

    ToTensord(keys=["t1w_gt", "t2f_gt", "t1w_inp", "t2f_inp", "age", "mask", "age_loss_mask"]),
])


# -------------------------
# VAL (uses "nonnoisyage")
# -------------------------
val_transforms = Compose([
    LoadImaged(keys=["t1w", "t2f", "nonnoisyage", "mask"], ensure_channel_first=True),
    Orientationd(keys=["t1w", "t2f", "nonnoisyage", "mask"], axcodes="RAS"),
    ScaleIntensityd(keys=["t1w", "t2f"], minv=0.0, maxv=1.0),

    RandRotate90d(keys=["t1w", "t2f", "nonnoisyage", "mask"], prob=0.5),
    SpatialPadd(keys=["t1w", "t2f", "nonnoisyage", "mask"], spatial_size=(256, 256, 256)),
    RandSpatialCropd(keys=["t1w", "t2f", "nonnoisyage", "mask"], roi_size=roi), 

    CopyItemsd(keys=["t1w", "t2f"], names=["t1w_gt", "t2f_gt"]),
    CopyItemsd(keys=["t1w", "t2f"], names=["t1w_inp", "t2f_inp"]),

    # ADD THIS: mask used for age loss after dropout
    CopyItemsd(keys=["mask"], names=["age_loss_mask"]),

    RandCoarseDropoutd(
        keys=["t1w_inp", "t2f_inp", "age_loss_mask"],
        holes=12,
        spatial_size=(32, 32, 32),
        fill_value=0,
        prob=1.0,
    ),

    DeleteItemsd(keys=["t1w", "t2f"]),

    ToTensord(keys=["t1w_gt", "t2f_gt", "t1w_inp", "t2f_inp", "nonnoisyage", "mask", "age_loss_mask"]),
])


# -------------------------
# TEST (deterministic: no rotate/crop by default)
# -------------------------
test_transforms = Compose([
    LoadImaged(keys=["t1w", "t2f", "nonnoisyage", "mask"], ensure_channel_first=True),
    Orientationd(keys=["t1w", "t2f", "nonnoisyage", "mask"], axcodes="RAS"),
    ScaleIntensityd(keys=["t1w", "t2f"], minv=0.0, maxv=1.0),
    #SpatialPadd(keys=["t1w", "t2f", "nonnoisyage", "mask"], spatial_size=(256, 256, 256)),
    CopyItemsd(keys=["t1w", "t2f"], names=["t1w_gt", "t2f_gt"]),
    CopyItemsd(keys=["t1w", "t2f"], names=["t1w_inp", "t2f_inp"]),

    # ADD THIS: mask used for age loss after dropout
    CopyItemsd(keys=["mask"], names=["age_loss_mask"]),

    RandCoarseDropoutd(
        keys=["t1w_inp", "t2f_inp", "age_loss_mask"],
        holes=12,
        spatial_size=(32, 32, 32),
        fill_value=0,
        prob=1.0,
    ),

    DeleteItemsd(keys=["t1w", "t2f"]),

    ToTensord(keys=["t1w_gt", "t2f_gt", "t1w_inp", "t2f_inp", "nonnoisyage", "mask", "age_loss_mask"]),
])