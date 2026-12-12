import os
import re
import argparse
import random
import numpy as np
import torch
import wandb
import pandas as pd
import nibabel as nib
import yaml
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    cohen_kappa_score,
    mean_absolute_error,
)

from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from collections import defaultdict

from monai.data import CacheDataset, ThreadDataLoader,list_data_collate, list_data_collate as monai_list_data_collate
from monai.transforms import (
    Compose, LoadImaged, ScaleIntensityd, CenterSpatialCropd, EnsureChannelFirstd,
    EnsureTyped, ConcatItemsd, DeleteItemsd, CastToTyped, SpatialPadd, MapTransform,
)
from monai.transforms import AsDiscrete
from monai.data import decollate_batch, MetaTensor
from monai.utils.enums import MetricReduction
from monai.config import print_config
from monai.networks.nets import SwinUNETR

print_config()
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
torch.backends.cudnn.benchmark = False
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# -----------------------------
#######transforms#############

class CropAroundBrainMaskd(MapTransform):
    def __init__(
        self,
        keys=("t1w", "t2f", "mask"),
        mask_key="mask",
        spatial_size=(192, 192, 192),
        margin=0,
    ):
        super().__init__(keys)

        self.mask_key = mask_key
        self.spatial_size = np.asarray(spatial_size, dtype=int)
        self.margin = margin

    def __call__(self, data):
        d = dict(data)
        mask = d[self.mask_key]

        # Expected shape: [C, H, W, D]
        mask_array = mask.detach().cpu().numpy()
        image_shape = np.array(mask_array.shape[1:])

        if np.any(image_shape < self.spatial_size):
            raise ValueError(
                f"Image shape {image_shape.tolist()} is smaller than "
                f"crop size {self.spatial_size.tolist()}. "
                "Apply SpatialPadd before this transform."
            )

        foreground = np.any(mask_array > 0, axis=0)
        coords = np.where(foreground)

        if len(coords[0]) == 0:
            raise ValueError("Brain mask is empty.")

        bbox_start = np.array([c.min() for c in coords])
        bbox_end = np.array([c.max() + 1 for c in coords])
        bbox_size = bbox_end - bbox_start

        # Allow brain removal only when the brain itself exceeds the crop.
        allow_partial_crop = bool(
            np.any(bbox_size > self.spatial_size)
        )

        required_size = bbox_size + 2 * self.margin

        if (
            not allow_partial_crop
            and np.any(required_size > self.spatial_size)
        ):
            raise ValueError(
                f"Brain bounding box {bbox_size.tolist()} fits, "
                f"but margin={self.margin} does not fit inside "
                f"{self.spatial_size.tolist()}."
            )

        center = (bbox_start + bbox_end) // 2
        crop_start = center - self.spatial_size // 2

        crop_start = np.maximum(crop_start, 0)
        crop_start = np.minimum(
            crop_start,
            image_shape - self.spatial_size,
        )

        crop_end = crop_start + self.spatial_size

        if not allow_partial_crop:
            if (
                np.any(bbox_start - crop_start < self.margin)
                or np.any(crop_end - bbox_end < self.margin)
            ):
                raise ValueError(
                    "Crop cannot preserve the requested brain margin."
                )

        # Get original file paths before cropping.
        paths = {}

        for key in self.keys:
            image = d[key]
            metadata = getattr(image, "meta", {}) or {}
            legacy_metadata = d.get(f"{key}_meta_dict", {}) or {}

            paths[key] = metadata.get(
                "filename_or_obj",
                legacy_metadata.get(
                    "filename_or_obj", "Path unavailable"
                ),
            )

        # Apply the identical crop to every modality and the mask.
        for key in self.keys:
            image = d[key]

            if tuple(image.shape[1:]) != tuple(image_shape):
                raise ValueError(
                    f"{key} has spatial shape {tuple(image.shape[1:])}, "
                    f"but the mask has shape {tuple(image_shape)}."
                )

            d[key] = image[
                :,
                int(crop_start[0]):int(crop_end[0]),
                int(crop_start[1]):int(crop_end[1]),
                int(crop_start[2]):int(crop_end[2]),
            ]

        original_voxels = int(
            torch.count_nonzero(mask > 0).item()
        )
        cropped_voxels = int(
            torch.count_nonzero(d[self.mask_key] > 0).item()
        )
        removed_voxels = original_voxels - cropped_voxels

        if allow_partial_crop:
            removed_percent = (
                100.0 * removed_voxels / original_voxels
            )

            message = [
                "\n[WARNING: PARTIAL BRAIN CROP]",
                f"Brain bounding box: {bbox_size.tolist()}",
                f"Crop size: {self.spatial_size.tolist()}",
                (
                    f"Removed mask voxels: {removed_voxels} "
                    f"({removed_percent:.2f}%)"
                ),
            ]

            for key, path in paths.items():
                message.append(f"{key}: {path}")

            print("\n".join(message) + "\n", flush=True)

        elif removed_voxels != 0:
            raise ValueError(
                "Unexpected removal of brain foreground voxels: "
                f"original={original_voxels}, "
                f"cropped={cropped_voxels}."
            )

        return d
# -----------------------------
# -----------------------------
# Train
# -----------------------------
# ============================================================
# TRAIN
# ============================================================
train_transforms = Compose([
    LoadImaged(
        keys=["img", "flair", "mask"],
        ensure_channel_first=True,
    ),

    ScaleIntensityd(
        keys=["img", "flair"],
        minv=0.0,
        maxv=1.0,
    ),
    SpatialPadd(keys=["img", "flair", "mask"], spatial_size=(192, 192, 192)),
    CropAroundBrainMaskd(
        keys=["img", "flair", "mask"],
        mask_key="mask",
        spatial_size=(192, 192, 192),
        margin=0,
    ),

    ConcatItemsd(
        keys=["img", "flair"],
        name="img",
        dim=0,
    ),

    DeleteItemsd(keys=["flair"]),

    EnsureTyped(
        keys=["img"],
        track_meta=True,
    ),
])


# ============================================================
# VALIDATION
# ============================================================
val_transforms = Compose([
    LoadImaged(
        keys=["img", "flair", "mask"],
        ensure_channel_first=True,
    ),

    ScaleIntensityd(
        keys=["img", "flair"],
        minv=0.0,
        maxv=1.0,
    ),
    SpatialPadd(keys=["img", "flair", "mask"], spatial_size=(192, 192, 192)),
    CropAroundBrainMaskd(
        keys=["img", "flair", "mask"],
        mask_key="mask",
        spatial_size=(192, 192, 192),
        margin=0,
    ),

    ConcatItemsd(
        keys=["img", "flair"],
        name="img",
        dim=0,
    ),

    DeleteItemsd(keys=["flair"]),

    EnsureTyped(
        keys=["img"],
        track_meta=True,
    ),
])


# ============================================================
# TEST
# ============================================================
test_transforms = Compose([
    LoadImaged(
        keys=["img", "flair", "mask"],
        ensure_channel_first=True,
    ),

    ScaleIntensityd(
        keys=["img", "flair"],
        minv=0.0,
        maxv=1.0,
    ),
    SpatialPadd(keys=["img", "flair", "mask"], spatial_size=(192, 192, 192)),
    CropAroundBrainMaskd(
        keys=["img", "flair", "mask"],
        mask_key="mask",
        spatial_size=(192, 192, 192),
        margin=0,
    ),

    ConcatItemsd(
        keys=["img", "flair"],
        name="img",
        dim=0,
    ),

    DeleteItemsd(keys=["flair"]),

    EnsureTyped(
        keys=["img"],
        track_meta=True,
    ),
])
import numpy as np
import torch

class EarlyStopping:
    def __init__(self, patience=300, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.early_stop = False
        self.best_epoch = 0

    def __call__(self, val_loss, epoch):

        if not np.isfinite(val_loss):
            return False

        # Check if validation loss improved
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_epoch = epoch

            return True  # New best model

        else:
            self.counter += 1

            if self.counter >= self.patience:
                self.early_stop = True

            return False

# -----------------------------
#########loading data#########
# -----------------------------

def load_data(
    directory_name,
    full_data_path,

    # Validation subjects per Fazekas class
    val_samples_class0=10,
    val_samples_class1=10,
    val_samples_class2=10,

    # Test subjects per Fazekas class
    test_samples_class0=10,
    test_samples_class1=10,
    test_samples_class2=5,

    # None = use the entire remaining training pool
    train_samples_total=None,

    train_transforms=train_transforms,
    val_transforms=val_transforms,
    test_transforms=test_transforms,

    cache_rate=1.0,
    num_workers=0,
    batch_size=2,
    seed=42,
):
    """
    Fazekas classification dataloader.

    Splitting strategy
    ------------------
    1. Reserve fixed validation and test subjects per class.
    2. Randomize subjects reproducibly within each class.
    3. Build one nested training ordering:
       - Phase A: select classes 0, 1, 2 equally.
       - Phase B: once balancing cannot continue, allocate
         additional subjects according to the remaining
         class distribution.
    4. Select the first train_samples_total subjects.

    Guarantees
    ----------
    - Fixed validation/test splits for the same seed and CSV.
    - Nested training subsets across different sizes.
    - Maximum class balance before proportional expansion.
    - No SubjectID overlap between train, val, and test.
    - Reproducible subject selection.

    Returns
    -------
    ds_train, train_loader,
    ds_val, val_loader,
    ds_test, test_loader
    """

    import os
    import numpy as np
    import pandas as pd

    from monai.data import CacheDataset, ThreadDataLoader
    from monai.data import list_data_collate

    # ============================================================
    # 1. LOAD AND VALIDATE CSV
    # ============================================================

    df = pd.read_csv(full_data_path)

    required_columns = {
        "SubjectID",
        "PVWMH_original",
        "t1w",
        "flair",
        "mask"
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required CSV columns: "
            f"{sorted(missing_columns)}"
        )

    df = df.dropna(
        subset=list(required_columns)
    ).copy()

    df["SubjectID"] = (
        df["SubjectID"].astype(str).str.strip()
    )

    df["t1w"] = (
        df["t1w"].astype(str).str.strip()
    )

    df["flair"] = (
        df["flair"].astype(str).str.strip()
    )

    df["mask"] = (
        df["mask"].astype(str).str.strip()
    )
    # Validate labels before converting to integers.
    labels_numeric = pd.to_numeric(
        df["PVWMH_original"],
        errors="coerce",
    )

    valid_labels = labels_numeric.isin([0, 1, 2])

    if not valid_labels.all():
        invalid = df.loc[
            ~valid_labels, "PVWMH_original"
        ].unique()

        raise ValueError(
            f"Invalid Fazekas labels: {invalid}"
        )

    df["PVWMH_original"] = (
        labels_numeric.astype(int)
    )

    df = df.reset_index(drop=True)

    # ============================================================
    # 2. CHECK THAT MRI FILES EXIST
    # ============================================================

    valid_paths = (
        df["t1w"].apply(os.path.isfile)
        &
        df["flair"].apply(os.path.isfile)
        &
        df["mask"].apply(os.path.isfile)
    )

    missing_files = df.loc[
        ~valid_paths,
        ["SubjectID", "t1w", "flair", "mask"],
    ]

    if not missing_files.empty:

        print(
            f"\n[Data] Excluding "
            f"{len(missing_files)} rows with missing MRI files.",
            flush=True,
        )

        print(
            missing_files.to_string(index=False),
            flush=True,
        )

    df = (
        df.loc[valid_paths]
        .copy()
        .reset_index(drop=True)
    )

    if df.empty:
        raise ValueError(
            "No subjects with valid T1w and FLAIR files."
        )

    # ============================================================
    # 3. CHECK SUBJECT UNIQUENESS
    # ============================================================

    duplicates = df[
        df["SubjectID"].duplicated(keep=False)
    ]

    if not duplicates.empty:

        print(
            duplicates[
                ["SubjectID", "PVWMH_original"]
            ].to_string(index=False)
        )

        raise ValueError(
            "Duplicate SubjectID values detected. "
            "Expected one row per subject."
        )

    # ============================================================
    # 4. VALIDATE CLASS DISTRIBUTION
    # ============================================================

    classes = [0, 1, 2]

    found_classes = set(
        df["PVWMH_original"].unique()
    )

    if found_classes != set(classes):
        raise ValueError(
            f"Expected classes {classes}; "
            f"found {sorted(found_classes)}."
        )

    print(
        "\n========== FULL FAZEKAS DATASET ==========",
        flush=True,
    )

    print(
        df["PVWMH_original"]
        .value_counts()
        .reindex(classes, fill_value=0),
        flush=True,
    )

    print(
        f"Total subjects: {len(df)}",
        flush=True,
    )

    # ============================================================
    # 5. DEFINE FIXED VALIDATION AND TEST COUNTS
    # ============================================================

    val_counts = {
        0: int(val_samples_class0),
        1: int(val_samples_class1),
        2: int(val_samples_class2),
    }

    test_counts = {
        0: int(test_samples_class0),
        1: int(test_samples_class1),
        2: int(test_samples_class2),
    }

    for cls in classes:

        if val_counts[cls] < 0 or test_counts[cls] < 0:
            raise ValueError(
                f"Negative split count for class {cls}."
            )

    # ============================================================
    # 6. FIXED CLASS-WISE TRAIN / VAL / TEST SPLIT
    # ============================================================

    train_parts = []
    val_parts = []
    test_parts = []

    for cls in classes:

        class_df = (
            df[df["PVWMH_original"] == cls]
            .copy()
            .reset_index(drop=True)
        )

        # Deterministic random selection within each class.
        # This is independent of train_samples_total.
        class_df = class_df.sample(
            frac=1.0,
            random_state=seed,
        ).reset_index(drop=True)

        n_test = test_counts[cls]
        n_val = val_counts[cls]

        n_reserved = n_test + n_val

        if len(class_df) < n_reserved:

            raise ValueError(
                f"Class {cls} has {len(class_df)} subjects, "
                f"but requires {n_test} test and "
                f"{n_val} validation subjects."
            )

        test_cls = class_df.iloc[
            :n_test
        ].copy()

        val_cls = class_df.iloc[
            n_test:n_reserved
        ].copy()

        train_cls = class_df.iloc[
            n_reserved:
        ].copy()

        test_parts.append(test_cls)
        val_parts.append(val_cls)
        train_parts.append(train_cls)

    train_pool_df = pd.concat(
        train_parts,
        ignore_index=True,
    )

    val_df = pd.concat(
        val_parts,
        ignore_index=True,
    )

    test_df = pd.concat(
        test_parts,
        ignore_index=True,
    )

    print(
        "\n========== AVAILABLE TRAINING POOL ==========",
        flush=True,
    )

    print(
        train_pool_df["PVWMH_original"]
        .value_counts()
        .reindex(classes, fill_value=0),
        flush=True,
    )

    print(
        f"Total available: {len(train_pool_df)}",
        flush=True,
    )

    # ============================================================
    # 7. BUILD FIXED RANDOM ORDER WITHIN EACH CLASS
    # ============================================================

    ordered_classes = {}

    for cls in classes:

        cls_df = train_pool_df[
            train_pool_df["PVWMH_original"] == cls
        ]

        ordered_classes[cls] = (
            cls_df.sample(
                frac=1.0,
                random_state=seed + 1000 + cls,
            )
            .reset_index(drop=True)
        )

    available_counts = {
        cls: len(ordered_classes[cls])
        for cls in classes
    }

    # ============================================================
    # 8. PHASE A: MAXIMUM BALANCED TRAINING SET
    # ============================================================

    # Example:
    # Available: 73 / 90 / 19
    # Balanced limit: 19 subjects per class
    # Maximum balanced total: 57

    min_class_count = min(
        available_counts.values()
    )

    max_balanced_total = (
        min_class_count * len(classes)
    )

    # Store subject selections as (class, position).
    # This creates one master ordering for all subset sizes.
    nested_indices = []

    selected_counts = {
        cls: 0 for cls in classes
    }

    for position in range(min_class_count):

        for cls in classes:

            nested_indices.append(
                (cls, position)
            )

            selected_counts[cls] += 1

    print(
        "\n========== BALANCED PHASE ==========",
        flush=True,
    )

    print(
        f"Subjects per class: {min_class_count}",
        flush=True,
    )

    print(
        f"Maximum balanced size: "
        f"{max_balanced_total}",
        flush=True,
    )

    # ============================================================
    # 9. PHASE B: PROPORTIONAL EXPANSION
    # ============================================================

    # After the balanced phase, allocate new subjects
    # in proportion to the remaining class counts.
    #
    # Example:
    # Original training pool: 73 / 90 / 19
    # Already selected:       19 / 19 / 19
    # Remaining:              54 / 71 / 0
    #
    # Additional subjects are allocated approximately
    # 54:71 between classes 0 and 1.
    #
    # A largest-deficit allocation rule is used so
    # that every prefix remains nested and approaches
    # the target remaining distribution.

    remaining_capacity = {
        cls: available_counts[cls] - min_class_count
        for cls in classes
    }

    total_remaining = sum(
        remaining_capacity.values()
    )

    additional_counts = {
        cls: 0 for cls in classes
    }

    for step in range(total_remaining):

        # Number of additional subjects after this step.
        target_total = step + 1

        eligible_classes = [
            cls for cls in classes
            if additional_counts[cls]
            < remaining_capacity[cls]
        ]

        if not eligible_classes:
            raise RuntimeError(
                "No eligible class remains during "
                "nested training selection."
            )

        # Ideal proportional allocation at this step
        # minus the number already allocated.
        def allocation_deficit(cls):

            ideal_count = (
                target_total
                * remaining_capacity[cls]
                / total_remaining
            )

            return (
                ideal_count - additional_counts[cls]
            )

        # Deterministic tie-breaking by class index.
        chosen_class = max(
            eligible_classes,
            key=lambda cls: (
                allocation_deficit(cls),
                -cls,
            ),
        )

        position = selected_counts[chosen_class]

        nested_indices.append(
            (chosen_class, position)
        )

        selected_counts[chosen_class] += 1
        additional_counts[chosen_class] += 1

    # ============================================================
    # 10. MATERIALIZE COMPLETE NESTED TRAINING ORDER
    # ============================================================

    nested_rows = []

    for cls, position in nested_indices:

        selected_row = (
            ordered_classes[cls]
            .iloc[[position]]
        )

        nested_rows.append(selected_row)

    nested_train_df = pd.concat(
        nested_rows,
        ignore_index=True,
    )

    if len(nested_train_df) != len(train_pool_df):

        raise RuntimeError(
            "Nested training order does not contain "
            "all available training subjects."
        )

    if nested_train_df["SubjectID"].duplicated().any():

        raise RuntimeError(
            "Duplicate subjects in nested training order."
        )

    if set(nested_train_df["SubjectID"]) != set(
        train_pool_df["SubjectID"]
    ):

        raise RuntimeError(
            "Nested training ordering is missing subjects."
        )

    # ============================================================
    # 11. SELECT REQUESTED TRAINING SIZE
    # ============================================================

    if train_samples_total is None:

        train_samples_total = len(nested_train_df)

    else:

        train_samples_total = int(
            train_samples_total
        )

    if not (
        1 <= train_samples_total <= len(nested_train_df)
    ):

        raise ValueError(
            f"train_samples_total must be between "
            f"1 and {len(nested_train_df)}. "
            f"Received {train_samples_total}."
        )

    # Critical:
    # Always select a prefix of the same master order.
    # This guarantees nesting.
    train_df = (
        nested_train_df
        .iloc[:train_samples_total]
        .copy()
        .reset_index(drop=True)
    )

    # ============================================================
    # 12. SHUFFLE FINAL SPLITS
    # ============================================================

    # Shuffling changes row order, not subject membership.
    # Therefore, it does not break nesting.

    train_df = train_df.sample(
        frac=1.0,
        random_state=seed,
    ).reset_index(drop=True)

    val_df = val_df.sample(
        frac=1.0,
        random_state=seed,
    ).reset_index(drop=True)

    test_df = test_df.sample(
        frac=1.0,
        random_state=seed,
    ).reset_index(drop=True)

    # ============================================================
    # 13. VERIFY NO SUBJECT LEAKAGE
    # ============================================================

    train_subjects = set(
        train_df["SubjectID"]
    )

    val_subjects = set(
        val_df["SubjectID"]
    )

    test_subjects = set(
        test_df["SubjectID"]
    )

    assert train_subjects.isdisjoint(
        val_subjects
    ), "Train/validation subject overlap detected."

    assert train_subjects.isdisjoint(
        test_subjects
    ), "Train/test subject overlap detected."

    assert val_subjects.isdisjoint(
        test_subjects
    ), "Validation/test subject overlap detected."

    # ============================================================
    # 14. PRINT FINAL DATASET DISTRIBUTIONS
    # ============================================================

    print(
        "\n========== FINAL DATASET SPLIT ==========",
        flush=True,
    )

    print(
        f"\nTraining: {len(train_df)}",
        flush=True,
    )

    print(
        train_df["PVWMH_original"]
        .value_counts()
        .reindex(classes, fill_value=0),
        flush=True,
    )

    print(
        f"\nValidation: {len(val_df)}",
        flush=True,
    )

    print(
        val_df["PVWMH_original"]
        .value_counts()
        .reindex(classes, fill_value=0),
        flush=True,
    )

    print(
        f"\nTest: {len(test_df)}",
        flush=True,
    )

    print(
        test_df["PVWMH_original"]
        .value_counts()
        .reindex(classes, fill_value=0),
        flush=True,
    )

    print(
        f"\nBalanced training limit: "
        f"{max_balanced_total}",
        flush=True,
    )

    print(
        "=========================================",
        flush=True,
    )

    # ============================================================
    # 15. SAVE TRAIN / VALIDATION / TEST CSV FILES
    # ============================================================

    os.makedirs(
        directory_name,
        exist_ok=True,
    )

    train_csv = os.path.join(
        directory_name,
        "train_set.csv",
    )

    val_csv = os.path.join(
        directory_name,
        "val_set.csv",
    )

    test_csv = os.path.join(
        directory_name,
        "test_set.csv",
    )

    cols = [
        "SubjectID",
        "PVWMH_original",
        "Age",
        "Sex",
        "t1w",
        "flair",
    ]

    cols = [
        col for col in cols
        if col in df.columns
    ]

    train_df[cols].to_csv(
        train_csv,
        index=False,
    )

    val_df[cols].to_csv(
        val_csv,
        index=False,
    )

    test_df[cols].to_csv(
        test_csv,
        index=False,
    )

    print(
        "\nSaved split CSV files:",
        flush=True,
    )

    print(f"Train: {train_csv}", flush=True)
    print(f"Val:   {val_csv}", flush=True)
    print(f"Test:  {test_csv}", flush=True)

    # ============================================================
    # 16. CONVERT DATAFRAMES TO MONAI DICTIONARIES
    # ============================================================

    def _to_monai_list(frame):

        records = []

        for _, row in frame.iterrows():

            records.append(
                {
                    "img": row["t1w"],
                    "flair": row["flair"],
                    "mask": row["mask"],
                    "label": int(
                        row["PVWMH_original"]
                    ),
                    "subject_id": str(
                        row["SubjectID"]
                    ),
                }
            )

        return records

    train_files = _to_monai_list(train_df)
    val_files = _to_monai_list(val_df)
    test_files = _to_monai_list(test_df)

    # ============================================================
    # 17. CREATE MONAI DATASETS
    # ============================================================

    ds_train = CacheDataset(
        data=train_files,
        transform=train_transforms,
        cache_rate=cache_rate,
        num_workers=num_workers,
    )

    ds_val = CacheDataset(
        data=val_files,
        transform=val_transforms,
        cache_rate=cache_rate,
        num_workers=num_workers,
    )

    ds_test = CacheDataset(
        data=test_files,
        transform=test_transforms,
        cache_rate=cache_rate,
        num_workers=num_workers,
    )

    # ============================================================
    # 18. CREATE MONAI DATALOADERS
    # ============================================================

    train_loader = ThreadDataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=list_data_collate,
    )

    val_loader = ThreadDataLoader(
        ds_val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=list_data_collate,
    )

    test_loader = ThreadDataLoader(
        ds_test,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=list_data_collate,
    )

    # ============================================================
    # 19. FINAL SUMMARY
    # ============================================================

    print(
        "\n========== DATALOADERS ==========",
        flush=True,
    )

    print(
        f"Train: {len(ds_train)} | "
        f"Val: {len(ds_val)} | "
        f"Test: {len(ds_test)}",
        flush=True,
    )

    print(
        "=================================\n",
        flush=True,
    )

    return (
        ds_train,
        train_loader,
        ds_val,
        val_loader,
        ds_test,
        test_loader,
    )

# def load_data(
#     directory_name,
#     full_data_path,

#     # ------------------------------------------------------------
#     # Number of VALIDATION subjects from each Fazekas class
#     # ------------------------------------------------------------
#     val_samples_class0=10,
#     val_samples_class1=10,
#     val_samples_class2=10,

#     # ------------------------------------------------------------
#     # Number of TEST subjects from each Fazekas class
#     # ------------------------------------------------------------
#     test_samples_class0=10,
#     test_samples_class1=10,
#     test_samples_class2=5,

#     # ------------------------------------------------------------
#     # Total number of TRAINING subjects
#     # None = use all remaining training subjects
#     #
#     # If a smaller number is specified, subjects are sampled
#     # proportionally according to the class distribution of
#     # the remaining training pool.
#     # ------------------------------------------------------------
#     train_samples_total=None,

#     train_transforms=train_transforms,
#     val_transforms=val_transforms,
#     test_transforms=test_transforms,

#     cache_rate=1.0,
#     num_workers=0,
#     batch_size=2,
#     seed=42,
# ):

#     # ============================================================
#     # 1. LOAD CSV
#     # ============================================================
#     df = pd.read_csv(full_data_path)

#     # Required columns for Fazekas classification
#     required = {
#         "SubjectID",
#         "PVWMH_original",
#         "t1w",
#         "flair",
#     }

#     missing = required - set(df.columns)

#     if missing:
#         raise ValueError(
#             f"Missing required columns {missing} "
#             f"in CSV {full_data_path}"
#         )

#     # ============================================================
#     # 2. REMOVE ROWS WITH MISSING REQUIRED VALUES
#     # ============================================================
#     df = df.dropna(
#         subset=[
#             "SubjectID",
#             "PVWMH_original",
#             "t1w",
#             "flair",
#         ]
#     ).reset_index(drop=True)

#     # Clean strings
#     df["SubjectID"] = (
#         df["SubjectID"]
#         .astype(str)
#         .str.strip()
#     )

#     df["t1w"] = (
#         df["t1w"]
#         .astype(str)
#         .str.strip()
#     )

#     df["flair"] = (
#         df["flair"]
#         .astype(str)
#         .str.strip()
#     )

#     # Fazekas score must be integer
#     df["PVWMH_original"] = (
#         df["PVWMH_original"]
#         .astype(int)
#     )

#     # ============================================================
#     # 3. CHECK THAT T1W AND FLAIR FILES EXIST
#     # ============================================================
#     def _exists(path):
#         return (
#             isinstance(path, str)
#             and os.path.exists(path)
#         )

#     exist_mask = (
#         df["t1w"].apply(_exists)
#         &
#         df["flair"].apply(_exists)
#     )

#     missing_files = df[~exist_mask]

#     if len(missing_files) > 0:

#         print(
#             f"\n[Data] Removing {len(missing_files)} subjects "
#             f"because T1w or FLAIR does not exist.",
#             flush=True,
#         )

#         print(
#             missing_files[
#                 [
#                     "SubjectID",
#                     "t1w",
#                     "flair",
#                 ]
#             ],
#             flush=True,
#         )

#     df = (
#         df[exist_mask]
#         .copy()
#         .reset_index(drop=True)
#     )

#     if len(df) == 0:
#         raise ValueError(
#             "No subjects with valid T1w and FLAIR paths."
#         )

#     # ============================================================
#     # 4. CHECK FOR DUPLICATE SUBJECT IDs
#     # ============================================================
#     #
#     # This splitting procedure assumes one row per subject.
#     #
#     duplicate_subjects = df[
#         df["SubjectID"].duplicated(keep=False)
#     ]

#     if len(duplicate_subjects) > 0:

#         print(
#             duplicate_subjects[
#                 [
#                     "SubjectID",
#                     "PVWMH_original",
#                 ]
#             ]
#         )

#         raise ValueError(
#             "Duplicate SubjectID values were found. "
#             "The current splitting procedure assumes "
#             "one row per subject."
#         )

#     # ============================================================
#     # 5. CHECK FAZEKAS CLASSES
#     # ============================================================
#     expected_classes = {0, 1, 2}

#     found_classes = set(
#         df["PVWMH_original"].unique()
#     )

#     unexpected_classes = (
#         found_classes - expected_classes
#     )

#     if unexpected_classes:
#         raise ValueError(
#             f"Unexpected Fazekas classes found: "
#             f"{sorted(unexpected_classes)}. "
#             f"Expected classes are 0, 1, and 2."
#         )

#     missing_classes = (
#         expected_classes - found_classes
#     )

#     if missing_classes:
#         raise ValueError(
#             f"Missing Fazekas classes: "
#             f"{sorted(missing_classes)}."
#         )

#     # ============================================================
#     # 6. PRINT FULL DATASET DISTRIBUTION
#     # ============================================================
#     print(
#         "\n========== FULL DATASET ==========",
#         flush=True,
#     )

#     print(
#         df["PVWMH_original"]
#         .value_counts()
#         .sort_index(),
#         flush=True,
#     )

#     print(
#         f"\nTotal subjects: {len(df)}",
#         flush=True,
#     )

#     print(
#         "==================================",
#         flush=True,
#     )

#     # ============================================================
#     # 7. DEFINE VALIDATION AND TEST COUNTS
#     # ============================================================
#     val_counts = {
#         0: int(val_samples_class0),
#         1: int(val_samples_class1),
#         2: int(val_samples_class2),
#     }

#     test_counts = {
#         0: int(test_samples_class0),
#         1: int(test_samples_class1),
#         2: int(test_samples_class2),
#     }

#     # Make sure requested counts are valid
#     for cls in expected_classes:

#         if val_counts[cls] < 0:
#             raise ValueError(
#                 f"Validation count for class {cls} "
#                 f"cannot be negative."
#             )

#         if test_counts[cls] < 0:
#             raise ValueError(
#                 f"Test count for class {cls} "
#                 f"cannot be negative."
#             )

#     # ============================================================
#     # 8. SPLIT EACH CLASS INTO
#     #    TRAINING POOL / VALIDATION / TEST
#     # ============================================================
#     train_parts = []
#     val_parts = []
#     test_parts = []

#     for cls in sorted(expected_classes):

#         class_df = (
#             df[
#                 df["PVWMH_original"] == cls
#             ]
#             .copy()
#             .reset_index(drop=True)
#         )

#         # --------------------------------------------------------
#         # Reproducibly shuffle subjects within this class
#         # --------------------------------------------------------
#         class_df = class_df.sample(
#             frac=1.0,
#             random_state=seed,
#         ).reset_index(drop=True)

#         n_val = val_counts[cls]
#         n_test = test_counts[cls]

#         n_reserved = n_val + n_test

#         if len(class_df) < n_reserved:

#             raise ValueError(
#                 f"Fazekas class {cls} contains only "
#                 f"{len(class_df)} subjects, but "
#                 f"{n_reserved} subjects are required "
#                 f"for validation + test "
#                 f"({n_val} validation + {n_test} test)."
#             )

#         # --------------------------------------------------------
#         # TEST SUBJECTS
#         # --------------------------------------------------------
#         test_cls = class_df.iloc[
#             :n_test
#         ].copy()

#         # --------------------------------------------------------
#         # VALIDATION SUBJECTS
#         # --------------------------------------------------------
#         val_cls = class_df.iloc[
#             n_test:n_test + n_val
#         ].copy()

#         # --------------------------------------------------------
#         # REMAINING SUBJECTS FORM THE TRAINING POOL
#         # --------------------------------------------------------
#         train_cls = class_df.iloc[
#             n_test + n_val:
#         ].copy()

#         test_parts.append(
#             test_cls
#         )

#         val_parts.append(
#             val_cls
#         )

#         train_parts.append(
#             train_cls
#         )

#     # ============================================================
#     # 9. COMBINE CLASSES
#     # ============================================================
#     train_df = pd.concat(
#         train_parts,
#         ignore_index=True,
#     )

#     val_df = pd.concat(
#         val_parts,
#         ignore_index=True,
#     )

#     test_df = pd.concat(
#         test_parts,
#         ignore_index=True,
#     )

#     # ============================================================
#     # 10. PRINT AVAILABLE TRAINING POOL
#     # ============================================================
#     print(
#         "\n========== TRAINING POOL ==========",
#         flush=True,
#     )

#     print(
#         train_df["PVWMH_original"]
#         .value_counts()
#         .sort_index(),
#         flush=True,
#     )

#     print(
#         f"\nAvailable training subjects: "
#         f"{len(train_df)}",
#         flush=True,
#     )

#     print(
#         "===================================",
#         flush=True,
#     )

#     #
#     # # The validation and test sets DO NOT change.
#     # # ============================================================

#     # if train_samples_total is not None:

#     #     train_samples_total = int(
#     #         train_samples_total
#     #     )

#     #     if train_samples_total <= 0:
#     #         raise ValueError(
#     #             "train_samples_total must be "
#     #             "greater than 0."
#     #         )

#     #     if train_samples_total > len(train_df):
#     #         raise ValueError(
#     #             f"Requested train_samples_total="
#     #             f"{train_samples_total}, but only "
#     #             f"{len(train_df)} training subjects "
#     #             f"are available after reserving "
#     #             f"validation and test subjects."
#     #         )

#     #     # --------------------------------------------------------
#     #     # Only subsample if requested size is smaller than
#     #     # the available training pool.
#     #     # --------------------------------------------------------
#     #     if train_samples_total < len(train_df):

#     #         train_df, _ = train_test_split(
#     #             train_df,
#     #             train_size=train_samples_total,
#     #             random_state=seed,
#     #             stratify=train_df["PVWMH_original"],
#     #         )

#     #         train_df = (
#     #             train_df
#     #             .copy()
#     #             .reset_index(drop=True)
#     #         )
#     # ============================================================
#     # 11. NESTED STRATIFIED TRAINING SUBSAMPLING
#     # ============================================================

#     if train_samples_total is not None:

#         train_samples_total = int(train_samples_total)

#         if not 1 <= train_samples_total <= len(train_df):
#             raise ValueError(
#                 f"train_samples_total must be between "
#                 f"1 and {len(train_df)}."
#             )

#         # Fixed random ordering within each class
#         class_groups = {}

#         for cls in [0, 1, 2]:

#             class_groups[cls] = (
#                 train_df[
#                     train_df["PVWMH_original"] == cls
#                 ]
#                 .sample(
#                     frac=1.0,
#                     random_state=seed + cls
#                 )
#                 .reset_index(drop=True)
#             )

#         # Original class proportions
#         class_counts = {
#             cls: len(class_groups[cls])
#             for cls in [0, 1, 2]
#         }

#         total_available = sum(class_counts.values())

#         selected_counts = {0: 0, 1: 0, 2: 0}
#         nested_parts = []

#         # Construct one nested ordering that tracks
#         # the original class proportions
#         for step in range(1, total_available + 1):

#             eligible = [
#                 cls for cls in [0, 1, 2]
#                 if selected_counts[cls] < class_counts[cls]
#             ]

#             # Choose the most underrepresented class
#             # relative to its target proportion
#             chosen = max(
#                 eligible,
#                 key=lambda cls: (
#                     step * class_counts[cls] / total_available
#                     - selected_counts[cls],
#                     -cls
#                 )
#             )

#             position = selected_counts[chosen]

#             nested_parts.append(
#                 class_groups[chosen].iloc[[position]]
#             )

#             selected_counts[chosen] += 1

#         nested_train_df = pd.concat(
#             nested_parts,
#             ignore_index=True
#         )

#         # Select first N subjects
#         train_df = (
#             nested_train_df
#             .iloc[:train_samples_total]
#             .copy()
#             .reset_index(drop=True)
#         )
#     # ============================================================
#     # 12. SHUFFLE FINAL SPLITS
#     # ============================================================
#     train_df = train_df.sample(
#         frac=1.0,
#         random_state=seed,
#     ).reset_index(drop=True)

#     val_df = val_df.sample(
#         frac=1.0,
#         random_state=seed,
#     ).reset_index(drop=True)

#     test_df = test_df.sample(
#         frac=1.0,
#         random_state=seed,
#     ).reset_index(drop=True)

#     # ============================================================
#     # 13. VERIFY NO SUBJECT LEAKAGE
#     # ============================================================
#     train_subjects = set(
#         train_df["SubjectID"]
#     )

#     val_subjects = set(
#         val_df["SubjectID"]
#     )

#     test_subjects = set(
#         test_df["SubjectID"]
#     )

#     assert train_subjects.isdisjoint(
#         val_subjects
#     ), (
#         "Subject overlap detected between "
#         "training and validation!"
#     )

#     assert train_subjects.isdisjoint(
#         test_subjects
#     ), (
#         "Subject overlap detected between "
#         "training and test!"
#     )

#     assert val_subjects.isdisjoint(
#         test_subjects
#     ), (
#         "Subject overlap detected between "
#         "validation and test!"
#     )

#     # ============================================================
#     # 14. PRINT FINAL DATASET DISTRIBUTIONS
#     # ============================================================
#     print(
#         "\n========== FINAL DATASET SPLIT ==========",
#         flush=True,
#     )

#     print(
#         f"\nTraining: {len(train_df)}",
#         flush=True,
#     )

#     print(
#         train_df["PVWMH_original"]
#         .value_counts()
#         .sort_index(),
#         flush=True,
#     )

#     print(
#         f"\nValidation: {len(val_df)}",
#         flush=True,
#     )

#     print(
#         val_df["PVWMH_original"]
#         .value_counts()
#         .sort_index(),
#         flush=True,
#     )

#     print(
#         f"\nTest: {len(test_df)}",
#         flush=True,
#     )

#     print(
#         test_df["PVWMH_original"]
#         .value_counts()
#         .sort_index(),
#         flush=True,
#     )

#     print(
#         "\n=========================================",
#         flush=True,
#     )

#     # ============================================================
#     # 15. SAVE TRAIN / VALIDATION / TEST CSV FILES
#     # ============================================================
#     os.makedirs(
#         directory_name,
#         exist_ok=True,
#     )

#     train_csv = os.path.join(
#         directory_name,
#         "train_set.csv",
#     )

#     val_csv = os.path.join(
#         directory_name,
#         "val_set.csv",
#     )

#     test_csv = os.path.join(
#         directory_name,
#         "test_set.csv",
#     )

#     # Keep metadata if those columns exist
#     cols = [
#         "SubjectID",
#         "PVWMH_original",
#         "Age",
#         "Sex",
#         "t1w",
#         "flair",
#     ]

#     cols = [
#         c for c in cols
#         if c in df.columns
#     ]

#     train_df[cols].to_csv(
#         train_csv,
#         index=False,
#     )

#     val_df[cols].to_csv(
#         val_csv,
#         index=False,
#     )

#     test_df[cols].to_csv(
#         test_csv,
#         index=False,
#     )

#     print(
#         "\nSaved split CSV files:",
#         flush=True,
#     )

#     print(
#         f"Train: {train_csv}",
#         flush=True,
#     )

#     print(
#         f"Val:   {val_csv}",
#         flush=True,
#     )

#     print(
#         f"Test:  {test_csv}",
#         flush=True,
#     )

#     # ============================================================
#     # 16. CONVERT DATAFRAMES TO MONAI DICTIONARIES
#     # ============================================================
#     def _to_monai_list(frame):

#         data = []

#         for _, row in frame.iterrows():

#             data.append(
#                 {
#                     # T1w image
#                     "img": row["t1w"],

#                     # FLAIR image
#                     "flair": row["flair"],

#                     # Fazekas class: 0, 1, or 2
#                     "label": int(
#                         row["PVWMH_original"]
#                     ),

#                     # Keep subject ID for evaluation/output
#                     "subject_id": str(
#                         row["SubjectID"]
#                     ),
#                 }
#             )

#         return data

#     train_files = _to_monai_list(
#         train_df
#     )

#     val_files = _to_monai_list(
#         val_df
#     )

#     test_files = _to_monai_list(
#         test_df
#     )

#     # ============================================================
#     # 17. CREATE MONAI DATASETS
#     # ============================================================
#     ds_train = CacheDataset(
#         data=train_files,
#         transform=train_transforms,
#         cache_rate=cache_rate,
#         num_workers=num_workers,
#     )

#     ds_val = CacheDataset(
#         data=val_files,
#         transform=val_transforms,
#         cache_rate=cache_rate,
#         num_workers=num_workers,
#     )

#     ds_test = CacheDataset(
#         data=test_files,
#         transform=test_transforms,
#         cache_rate=cache_rate,
#         num_workers=num_workers,
#     )

#     # ============================================================
#     # 18. CREATE DATA LOADERS
#     # ============================================================
#     train_loader = ThreadDataLoader(
#         ds_train,
#         batch_size=batch_size,
#         shuffle=True,
#         num_workers=num_workers,
#         collate_fn=monai_list_data_collate,
#     )

#     val_loader = ThreadDataLoader(
#         ds_val,
#         batch_size=batch_size,
#         shuffle=False,
#         num_workers=num_workers,
#         collate_fn=monai_list_data_collate,
#     )

#     test_loader = ThreadDataLoader(
#         ds_test,
#         batch_size=1,
#         shuffle=False,
#         num_workers=num_workers,
#         collate_fn=monai_list_data_collate,
#     )

#     # ============================================================
#     # 19. FINAL SUMMARY
#     # ============================================================
#     print(
#         "\n========== DATALOADERS ==========",
#         flush=True,
#     )

#     print(
#         f"Train: {len(ds_train)} | "
#         f"Val: {len(ds_val)} | "
#         f"Test: {len(ds_test)}",
#         flush=True,
#     )

#     print(
#         "=================================\n",
#         flush=True,
#     )

#     return (
#         ds_train,
#         train_loader,
#         ds_val,
#         val_loader,
#         ds_test,
#         test_loader,
#     )

# load_last_model utility
def load_last_model(
    model,
    optimizer,
    scheduler,
    directory_name,
    pretrained_model_path=None,
    device="cuda",
):
    """
    Load model weights for Fazekas classification.

    Two cases are supported:

    1. RESUME:
       If a Fazekas classification checkpoint exists in
       directory_name, restore:
           - full classifier model
           - optimizer
           - scheduler
           - epoch
           - validation loss
           - validation QWK
           - best QWK

    2. WARM START:
       If no classification checkpoint exists, but
       pretrained_model_path is provided, load ONLY the
       pretrained SwinUNETR encoder (swinViT).

       Segmentation decoder/output layers are ignored.

    Returns
    -------
    model
    optimizer
    scheduler
    start_epoch
    last_val_loss
    last_val_qwk
    best_qwk
    """

    # ============================================================
    # 1. FIND EXISTING FAZEKAS CLASSIFICATION CHECKPOINT
    # ============================================================

    checkpoint_path = os.path.join(
        directory_name,
        "last_model.pth"
    )

    # ============================================================
    # 2. RESUME EXISTING FAZEKAS CLASSIFICATION RUN
    # ============================================================

    if os.path.exists(checkpoint_path):

        print(
            f"\n[Checkpoint] Resuming Fazekas classification "
            f"from:\n{checkpoint_path}",
            flush=True,
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
        )

        # --------------------------------------------------------
        # Get model state dictionary
        # --------------------------------------------------------

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        else:
            state_dict = checkpoint

        # --------------------------------------------------------
        # Remove DataParallel "module." prefix if present
        # --------------------------------------------------------

        cleaned_state_dict = {}

        for key, value in state_dict.items():

            if key.startswith("module."):
                key = key[len("module."):]

            cleaned_state_dict[key] = value

        # --------------------------------------------------------
        # Load COMPLETE classification model
        #
        # This includes:
        #   backbone.swinViT
        #   fc1
        #   fc2
        # --------------------------------------------------------

        model_to_load = (
            model.module
            if hasattr(model, "module")
            else model
        )

        model_to_load.load_state_dict(
            cleaned_state_dict,
            strict=True,
        )

        print(
            "[Checkpoint] Full Fazekas classifier restored.",
            flush=True,
        )

        # --------------------------------------------------------
        # Restore optimizer
        # --------------------------------------------------------

        if (
            isinstance(checkpoint, dict)
            and "optimizer_state_dict" in checkpoint
        ):
            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

            print(
                "[Checkpoint] Optimizer restored.",
                flush=True,
            )

        # --------------------------------------------------------
        # Restore scheduler
        # --------------------------------------------------------

        if (
            scheduler is not None
            and isinstance(checkpoint, dict)
            and "scheduler_state_dict" in checkpoint
            and checkpoint["scheduler_state_dict"] is not None
        ):
            scheduler.load_state_dict(
                checkpoint["scheduler_state_dict"]
            )

            print(
                "[Checkpoint] Scheduler restored.",
                flush=True,
            )

        # --------------------------------------------------------
        # Restore training state
        # --------------------------------------------------------

        saved_epoch = checkpoint.get(
            "epoch",
            -1,
        )

        start_epoch = saved_epoch + 1

        last_val_loss = checkpoint.get(
            "val_loss",
            float("inf"),
        )

        last_val_qwk = checkpoint.get(
            "val_qwk",
            float("-inf"),
        )

        best_qwk = checkpoint.get(
            "best_qwk",
            last_val_qwk,
        )
        # --------------------------------------------------------
        # Restore early stopping state
        # --------------------------------------------------------
        early_stopping_state = checkpoint.get(
            "early_stopping_state",
            None
        )

        if early_stopping_state is not None:
            print(
                "[Checkpoint] Early stopping state found | "
                f"Best loss: {early_stopping_state['best_loss']:.6f} | "
                f"Counter: {early_stopping_state['counter']}",
                flush=True,
            )
        else:
            print(
                "[Checkpoint] No early stopping state found.",
                flush=True,
            )

        print(
            f"[Checkpoint] Resume epoch: {start_epoch}",
            flush=True,
        )

        print(
            f"[Checkpoint] Last validation loss: "
            f"{last_val_loss}",
            flush=True,
        )

        print(
            f"[Checkpoint] Last validation QWK: "
            f"{last_val_qwk}",
            flush=True,
        )

        print(
            f"[Checkpoint] Best QWK: "
            f"{best_qwk}",
            flush=True,
        )

        return (
            model,
            optimizer,
            scheduler,
            start_epoch,
            last_val_loss,
            last_val_qwk,
            best_qwk,
            early_stopping_state,
        )

    # ============================================================
    # 3. NO CLASSIFICATION CHECKPOINT:
    #    WARM START FROM PRETRAINED SWINUNETR
    # ============================================================

    if (
        pretrained_model_path is not None
        and os.path.exists(pretrained_model_path)
    ):

        print(
            f"\n[Checkpoint] No Fazekas checkpoint found.",
            flush=True,
        )

        print(
            f"[Checkpoint] Loading pretrained SwinUNETR "
            f"encoder from:\n{pretrained_model_path}",
            flush=True,
        )

        checkpoint = torch.load(
            pretrained_model_path,
            map_location=device,
            weights_only=False,
        )
        # --------------------------------------------------------
        # Extract state dictionary
        # --------------------------------------------------------

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

            pretrained_state = checkpoint[
                "model_state_dict"
            ]

        elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:

            pretrained_state = checkpoint[
                "state_dict"
            ]

        else:

            pretrained_state = checkpoint

        # --------------------------------------------------------
        # Remove DataParallel prefix
        # --------------------------------------------------------

        cleaned_state = {}

        for key, value in pretrained_state.items():

            if key.startswith("module."):
                key = key[len("module."):]

            cleaned_state[key] = value

        # ========================================================
        # 4. LOAD COMPLETE PRETRAINED ENCODER
        # ========================================================
        #
        # Complete encoder used by the original pretrained model:
        #
        #   swinViT
        #   encoder1
        #   encoder2
        #   encoder3
        #   encoder4
        #   encoder10
        #
        # Decoder and old prediction heads are NOT loaded.
        # ========================================================

        model_to_load = (
            model.module
            if hasattr(model, "module")
            else model
        )

        pretrained_encoder_modules = [
            "swinViT",
            "encoder1",
            "encoder2",
            "encoder3",
            "encoder4",
            "encoder10",
        ]

        # State dictionary of the NEW Fazekas backbone
        target_state = model_to_load.backbone.state_dict()

        encoder_state = {}

        for key, value in cleaned_state.items():

            # ----------------------------------------------------
            # Handle checkpoint saved from wrapper:
            # backbone.swinViT....
            # backbone.encoder1....
            # etc.
            # ----------------------------------------------------
            if key.startswith("backbone."):
                candidate_key = key[len("backbone."):]

            else:
                candidate_key = key

            # ----------------------------------------------------
            # Keep ONLY complete encoder modules
            # ----------------------------------------------------
            if not any(
                candidate_key.startswith(module_name + ".")
                for module_name in pretrained_encoder_modules
            ):
                continue

            # ----------------------------------------------------
            # Make sure parameter exists in current backbone
            # ----------------------------------------------------
            if candidate_key not in target_state:
                print(
                    f"[Warm Start] Skipping unknown key: "
                    f"{candidate_key}",
                    flush=True,
                )
                continue

            # ----------------------------------------------------
            # Make sure tensor shapes match
            # ----------------------------------------------------
            if target_state[candidate_key].shape != value.shape:
                print(
                    f"[Warm Start] Shape mismatch: "
                    f"{candidate_key}\n"
                    f"    pretrained: {tuple(value.shape)}\n"
                    f"    current:    "
                    f"{tuple(target_state[candidate_key].shape)}",
                    flush=True,
                )
                continue

            encoder_state[candidate_key] = value


        if len(encoder_state) == 0:
            raise RuntimeError(
                "No complete encoder parameters were found "
                "in the pretrained checkpoint. "
                "Check checkpoint key names."
            )


        # ========================================================
        # 5. LOAD COMPLETE ENCODER INTO BACKBONE
        # ========================================================

        incompatible = (
            model_to_load.backbone.load_state_dict(
                encoder_state,
                strict=False,
            )
        )


        print(
            f"\n[Warm Start] Loaded "
            f"{len(encoder_state)} pretrained encoder tensors.",
            flush=True,
        )


        # ========================================================
        # 6. VERIFY EACH ENCODER COMPONENT WAS LOADED
        # ========================================================

        print(
            "\n========== PRETRAINED ENCODER LOADING ==========",
            flush=True,
        )

        for module_name in pretrained_encoder_modules:

            prefix = module_name + "."

            n_loaded = sum(
                1
                for key in encoder_state
                if key.startswith(prefix)
            )

            print(
                f"{module_name:10s}: "
                f"{n_loaded} tensors loaded",
                flush=True,
            )

        print(
            "================================================\n",
            flush=True,
        )


        # ========================================================
        # 7. EXPECTED MISSING KEYS
        # ========================================================
        #
        # Missing decoder/output keys are EXPECTED because
        # they are intentionally not transferred.
        # ========================================================

        unexpected_missing = []

        for key in incompatible.missing_keys:

            if any(
                key.startswith(module_name + ".")
                for module_name in pretrained_encoder_modules
            ):
                unexpected_missing.append(key)


        if len(unexpected_missing) > 0:

            print(
                "\nWARNING: Some COMPLETE ENCODER parameters "
                "were NOT loaded:",
                flush=True,
            )

            for key in unexpected_missing:
                print(
                    f"    {key}",
                    flush=True,
                )

        else:

            print(
                "[Warm Start] All expected complete encoder "
                "parameters were loaded successfully.",
                flush=True,
            )


        if len(incompatible.unexpected_keys) > 0:

            print(
                "\n[Warm Start] Unexpected keys:",
                flush=True,
            )

            for key in incompatible.unexpected_keys:
                print(
                    f"    {key}",
                    flush=True,
                )


        # --------------------------------------------------------
        # New Fazekas classification head remains random
        # --------------------------------------------------------

        print(
            "\n[Warm Start] Complete pretrained encoder loaded:\n"
            "    swinViT\n"
            "    encoder1\n"
            "    encoder2\n"
            "    encoder3\n"
            "    encoder4\n"
            "    encoder10\n"
            "\nClassification head (fc1 + fc2) remains "
            "newly initialized.",
            flush=True,
        )
 

    # ============================================================
    # 6. NO CHECKPOINT AT ALL
    # ============================================================

    else:

        if pretrained_model_path is None:

            print(
                "\n[Checkpoint] No pretrained model specified. "
                "Training from scratch.",
                flush=True,
            )

        else:

            print(
                f"\n[Checkpoint] Pretrained model does not exist:\n"
                f"{pretrained_model_path}",
                flush=True,
            )

            print(
                "[Checkpoint] Training from scratch.",
                flush=True,
            )

    # ============================================================
    # 7. NEW TRAINING RUN
    # ============================================================

    start_epoch = 0

    last_val_loss = float("inf")

    last_val_qwk = float("-inf")

    best_qwk = float("-inf")
    early_stopping_state = None

    return (
        model,
        optimizer,
        scheduler,
        start_epoch,
        last_val_loss,
        last_val_qwk,
        best_qwk,
        early_stopping_state,
    )

def apply_training_strategy(
    model,
    strategy: str
):

    s = (
        strategy or ""
    ).lower().strip()

    if s in (
        "classifier",
        "classifier_only",
        "head",
        "head_only",
    ):

        freeze_encoder_train_classifier(
            model
        )

    elif s in (
        "finetune",
        "encoder_classifier",
        "encoder+classifier",
        "all",
    ):

        unfreeze_encoder_and_classifier(
            model
        )

    else:

        raise ValueError(
            f"Unknown training strategy "
            f"'{strategy}'. "
            f"Use 'classifier_only' "
            f"or 'finetune'."
        )

def apply_strategy_schedule(epoch: int, model, optimizer, schedule):
    """
    If schedule has an entry for this epoch, apply it:
      - freeze/unfreeze strategy
      - rebuild optimizer so it only includes trainable params
      - optionally set lr

    schedule example:
      [{"epoch": 1, "strategy": "head", "lr": 1e-3}, ...]
    """
    if not schedule:
        return optimizer, False, None

    # get all events that match this epoch (if multiple, last one wins)
    events = [it for it in schedule if int(it.get("epoch", -1)) == int(epoch)]
    if not events:
        return optimizer, False, None

    event = events[-1]
    strategy = event.get("strategy", None)
    lr = event.get("lr", None)

    apply_training_strategy(model, strategy)

    # IMPORTANT: optimizer must be rebuilt after changing requires_grad
    #optimizer = rebuild_optimizer_same_hparams(optimizer, model)

    # optional lr update
    if lr is not None:
        set_lr(optimizer, float(lr))

    print(f"[Schedule] Epoch {epoch}: strategy='{strategy}', lr={lr}", flush=True)
    return optimizer, True, event
def _finite(x: torch.Tensor) -> bool:
    return torch.isfinite(x).all().item() if isinstance(x, torch.Tensor) else True


def _wb_log(data: dict):
    if getattr(wandb, "run", None) is not None:
        try:
            wandb.log(data)
        except Exception as e:
            print(f"[wandb] log skipped: {e}", flush=True)
def freeze_encoder_train_classifier(model):

    m = (
        model.module
        if hasattr(model, "module")
        else model
    )

    # Freeze everything
    for p in m.parameters():
        p.requires_grad = False

    # Train nonlinear classification head
    for p in m.fc1.parameters():
        p.requires_grad = True

    for p in m.fc2.parameters():
        p.requires_grad = True

    n_train = sum(
        p.numel()
        for p in m.parameters()
        if p.requires_grad
    )

    n_total = sum(
        p.numel()
        for p in m.parameters()
    )

    print(
        f"[Classifier only] "
        f"{n_train}/{n_total} "
        f"({100*n_train/n_total:.2f}%) trainable"
    )
def unfreeze_encoder_and_classifier(model):
    """
    Fine-tune the complete SwinUNETR encoder and the Fazekas
    classification head.

    Trainable:
        - swinViT
        - encoder1
        - encoder2
        - encoder3
        - encoder4
        - encoder10
        - fc1
        - fc2

    Frozen:
        - decoder1-5
        - out_recon
        - out_age
        - any other unused backbone components
    """

    m = model.module if hasattr(model, "module") else model

    # ----------------------------------------------------------
    # First freeze EVERYTHING
    # ----------------------------------------------------------
    for p in m.parameters():
        p.requires_grad = False


    # ----------------------------------------------------------
    # Swin Transformer encoder
    # ----------------------------------------------------------
    for p in m.backbone.swinViT.parameters():
        p.requires_grad = True


    # ----------------------------------------------------------
    # UNETR convolutional encoder blocks
    # ----------------------------------------------------------
    for p in m.backbone.encoder1.parameters():
        p.requires_grad = True

    for p in m.backbone.encoder2.parameters():
        p.requires_grad = True

    for p in m.backbone.encoder3.parameters():
        p.requires_grad = True

    for p in m.backbone.encoder4.parameters():
        p.requires_grad = True

    for p in m.backbone.encoder10.parameters():
        p.requires_grad = True


    # ----------------------------------------------------------
    # Fazekas classification head
    # ----------------------------------------------------------
    for p in m.fc1.parameters():
        p.requires_grad = True

    for p in m.fc2.parameters():
        p.requires_grad = True


    # ----------------------------------------------------------
    # Diagnostics
    # ----------------------------------------------------------
    trainable = sum(
        p.numel()
        for p in m.parameters()
        if p.requires_grad
    )

    total = sum(
        p.numel()
        for p in m.parameters()
    )

    print(
        f"[Complete encoder + classifier] "
        f"{trainable}/{total} "
        f"({100.0 * trainable / total:.2f}%) trainable"
    )

def rebuild_optimizer_same_hparams(optimizer, model):
    opt_class = type(optimizer)
    defaults = optimizer.defaults.copy()  # keeps lr, betas, weight_decay, etc.
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    return opt_class(trainable_params, **defaults)

def set_lr(optimizer, lr: float):
    for pg in optimizer.param_groups:
        pg["lr"] = lr

def _peek_batch(name, loader):

    try:
        b = next(iter(loader))

    except StopIteration:
        print(f"[{name}] loader is EMPTY!")
        return

    info = {}

    for k, v in b.items():

        if torch.is_tensor(v):

            info[k] = {
                "dtype": str(v.dtype),
                "shape": tuple(v.shape),
                "device": str(v.device),
            }

        else:

            info[k] = {
                "type": type(v).__name__
            }

    print(
        f"[{name}] sample batch summary:",
        info,
        flush=True
    )

    # -------------------------------
    # Image
    # -------------------------------
    if "img" not in b:
        raise RuntimeError(
            f"[{name}] missing 'img'"
        )

    if not torch.is_tensor(b["img"]):
        raise RuntimeError(
            f"[{name}] img must be tensor."
        )

    if b["img"].ndim != 5:
        raise RuntimeError(
            f"[{name}] img shape "
            f"{tuple(b['img'].shape)}; "
            f"expected [B,C,H,W,D]."
        )

    # -------------------------------
    # Classification label
    # -------------------------------
    if "label" not in b:
        raise RuntimeError(
            f"[{name}] missing 'label'"
        )

    if not torch.is_tensor(b["label"]):
        raise RuntimeError(
            f"[{name}] label must be tensor."
        )

    print(
        f"[{name}] img: {tuple(b['img'].shape)} | "
        f"label: {tuple(b['label'].shape)}",
        flush=True
    )

@torch.no_grad()
# def inspect_swin_shapes(model, sample_x):

#     model.eval()

#     # Get Swin hidden states
#     hidden_states = model.backbone.swinViT(
#         sample_x,
#         model.backbone.normalize
#     )

#     print("\n========== SWIN FEATURE SHAPES ==========")

#     for i, h in enumerate(hidden_states):
#         print(
#             f"hidden_states[{i}] = "
#             f"{tuple(h.shape)}"
#         )

#     # Same deepest encoder representation used by classifier
#     enc4 = model.backbone.encoder10(
#         hidden_states[4]
#     )

#     print(
#         "\nDeepest encoder feature:",
#         tuple(enc4.shape)
#     )

#     # Same pooling used by classifier
#     pooled = model.pool(enc4)

#     print(
#         "After MaxPool:",
#         tuple(pooled.shape)
#     )

#     print(
#         "Flattened classifier features:",
#         pooled[0].numel()
#     )

#     print("========================================\n")

#     return pooled[0].numel()

@torch.no_grad()
def inspect_swin_shapes(model, sample_x):

    model.eval()

    # ---------------------------------------------------------
    # Make sure input is on the SAME device as the model
    # ---------------------------------------------------------
    model_device = next(model.parameters()).device
    sample_x = sample_x.to(model_device)

    print("\n========== SWIN FEATURE SHAPES ==========")
    print("Model device:", model_device)
    print("Input device:", sample_x.device)
    print("Input shape:", tuple(sample_x.shape))

    # ---------------------------------------------------------
    # Swin hidden states
    # ---------------------------------------------------------
    hidden_states = model.backbone.swinViT(
        sample_x,
        model.backbone.normalize
    )

    for i, h in enumerate(hidden_states):
        print(
            f"hidden_states[{i}] = "
            f"{tuple(h.shape)}"
        )

    # ---------------------------------------------------------
    # Encoder representations
    # ---------------------------------------------------------
    enc0 = model.backbone.encoder1(
        sample_x
    )

    enc1 = model.backbone.encoder2(
        hidden_states[0]
    )

    enc2 = model.backbone.encoder3(
        hidden_states[1]
    )

    enc3 = model.backbone.encoder4(
        hidden_states[2]
    )

    enc4 = model.backbone.encoder10(
        hidden_states[4]
    )

    print("\nEncoder feature shapes:")
    print("enc0:", tuple(enc0.shape))
    print("enc1:", tuple(enc1.shape))
    print("enc2:", tuple(enc2.shape))
    print("enc3:", tuple(enc3.shape))
    print("enc4:", tuple(enc4.shape))

    # ---------------------------------------------------------
    # Adaptive average pooling
    # ---------------------------------------------------------
    p0 = model.pool(enc0)
    p1 = model.pool(enc1)
    p2 = model.pool(enc2)
    p3 = model.pool(enc3)
    p4 = model.pool(enc4)

    print("\nAfter AdaptiveAvgPool3d((2, 2, 2)):")
    print("p0:", tuple(p0.shape))
    print("p1:", tuple(p1.shape))
    print("p2:", tuple(p2.shape))
    print("p3:", tuple(p3.shape))
    print("p4:", tuple(p4.shape))

    # ---------------------------------------------------------
    # Flatten
    # ---------------------------------------------------------
    f0 = torch.flatten(p0, start_dim=1)
    f1 = torch.flatten(p1, start_dim=1)
    f2 = torch.flatten(p2, start_dim=1)
    f3 = torch.flatten(p3, start_dim=1)
    f4 = torch.flatten(p4, start_dim=1)

    print("\nFlattened feature shapes:")
    print("f0:", tuple(f0.shape))
    print("f1:", tuple(f1.shape))
    print("f2:", tuple(f2.shape))
    print("f3:", tuple(f3.shape))
    print("f4:", tuple(f4.shape))

    # ---------------------------------------------------------
    # Concatenate
    # ---------------------------------------------------------
    features = torch.cat(
        [f0, f1, f2, f3, f4],
        dim=1
    )

    print(
        "\nConcatenated classifier features:",
        tuple(features.shape)
    )

    print(
        "Number of classifier features:",
        features.shape[1]
    )

    print(
        "fc1 expects:",
        model.fc1.in_features
    )

    # ---------------------------------------------------------
    # Verify classifier dimensions
    # ---------------------------------------------------------
    assert features.shape[1] == model.fc1.in_features, (
        f"Feature mismatch: produced "
        f"{features.shape[1]} features, but "
        f"fc1 expects {model.fc1.in_features}"
    )

    print("Feature size matches fc1 ✓")
    print("========================================\n")

    return features.shape[1]


def train(
    train_loader,
    train_csv,
    val_loader,
    model,
    optimizer,
    scheduler,
    max_epochs,
    directory_name,

    start_epoch=1,


    # Best classification metric
    best_qwk=float("-inf"),

    # Gradient accumulation
    effective_batch_size=2,
    max_grad_norm=None,

    # Training strategy
    training_strategy=None,
    strategy_schedule=None,
    early_stopping_state=None,
):

    # ============================================================
    # DEVICE
    # ============================================================
    device = next(
        model.parameters()
    ).device

    model.to(device)

    os.makedirs(
        directory_name,
        exist_ok=True,
    )

    # ============================================================
    # SANITY CHECK
    # ============================================================
    _peek_batch(
        "TRAIN",
        train_loader
    )

    _peek_batch(
        "VAL",
        val_loader
    )

    # ============================================================
    # GRADIENT ACCUMULATION
    # ============================================================
    try:

        first_batch = next(
            iter(train_loader)
        )

        physical_bs = int(
            first_batch["img"].shape[0]
        )

    except Exception:

        physical_bs = 1

    accum_steps = max(
        1,
        effective_batch_size
        // max(1, physical_bs)
    )

    if (
        effective_batch_size
        % max(1, physical_bs)
        != 0
    ):

        print(
            f"[GradAccum] Warning: "
            f"effective_batch_size="
            f"{effective_batch_size} is not divisible "
            f"by physical batch size={physical_bs}. "
            f"Using accum_steps={accum_steps}. "
            f"Effective batch size ≈ "
            f"{accum_steps * physical_bs}.",
            flush=True,
        )

    print(
        f"[GradAccum] "
        f"physical_bs={physical_bs} | "
        f"accum_steps={accum_steps} | "
        f"effective_bs≈"
        f"{accum_steps * physical_bs}",
        flush=True,
    )

    # ============================================================
    # LOSS
    # ============================================================
    #
    # IMPORTANT:
    # model returns RAW LOGITS.
    #
    # Do NOT apply softmax before CrossEntropyLoss.
    #
    loss_fn = nn.CrossEntropyLoss()

    # ============================================================
    # CHECKPOINT PATHS
    # ============================================================
    best_model_path = os.path.join(
        directory_name,
        "best_model.pth"
    )

    last_model_path = os.path.join(
        directory_name,
        "last_model.pth"
    )

    # ============================================================
    # CURVES
    # ============================================================
    epochs_list = []

    train_losses = []
    val_losses = []

    train_qwk_scores = []
    val_qwk_scores = []

    train_f1_scores = []
    val_f1_scores = []

    val_balanced_acc_scores = []

    # ============================================================
    # MAKE SURE NEW RUN STARTS AT EPOCH 1
    # ============================================================
    start_epoch = max(
        1,
        int(start_epoch)
    )

    # ============================================================
    # INITIALIZE / RESTORE EARLY STOPPING
    # ============================================================

    early_stopping = EarlyStopping(
        patience=300,
        min_delta=0.001
    )

    if early_stopping_state is not None:

        early_stopping.best_loss = float(
            early_stopping_state["best_loss"]
        )

        early_stopping.best_epoch = int(
            early_stopping_state["best_epoch"]
        )

        early_stopping.counter = int(
            early_stopping_state["counter"]
        )

        early_stopping.early_stop = (
            early_stopping.counter >= early_stopping.patience
        )

        print(
            f"[EarlyStopping] Restored | "
            f"Best loss={early_stopping.best_loss:.6f} | "
            f"Best epoch={early_stopping.best_epoch} | "
            f"Counter={early_stopping.counter}/{early_stopping.patience}",
            flush=True,
        )

    else:

        print(
            "[EarlyStopping] Starting fresh.",
            flush=True,
        )

    if early_stopping.early_stop:
        print(
            "[EarlyStopping] Patience was already reached "
            "in the saved checkpoint. Skipping training.",
            flush=True,
        )
        return best_qwk

    # ============================================================
    # EPOCH LOOP
    # ============================================================
    for epoch in range(
        start_epoch,
        max_epochs + 1
    ):

        print(
            f"\n======================================",
            flush=True,
        )

        print(
            f"Epoch {epoch}/{max_epochs}",
            flush=True,
        )

        print(
            f"LR: "
            f"{optimizer.param_groups[0]['lr']:.8f}",
            flush=True,
        )

        print(
            f"======================================",
            flush=True,
        )

        # ========================================================
        # TRAINING STRATEGY
        # ========================================================
        if strategy_schedule:

            optimizer, did_switch, _ = (
                apply_strategy_schedule(
                    epoch,
                    model,
                    optimizer,
                    strategy_schedule,
                )
            )

        elif (
            training_strategy is not None
            and epoch == start_epoch
        ):

            apply_training_strategy(
                model,
                training_strategy
            )

            print(
                f"[Strategy] Using fixed strategy: "
                f"{training_strategy}",
                flush=True,
            )

        # ========================================================
        # TRAIN
        # ========================================================
        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        train_loss_sum = 0.0
        train_batches = 0

        train_true = []
        train_pred = []

        opt_steps = 0

        for batch_idx, batch in enumerate(
            train_loader
        ):

            try:

                # ------------------------------------------------
                # INPUT
                #
                # Expected:
                # [B, 2, 128, 128, 128]
                # ------------------------------------------------
                x = batch["img"].to(
                    device,
                    non_blocking=True,
                )

                # ------------------------------------------------
                # LABEL
                #
                # Expected:
                # [B]
                #
                # Values:
                # 0, 1, 2
                # ------------------------------------------------
                y = batch["label"].to(
                    device,
                    non_blocking=True,
                ).long()

                # Make sure labels are [B]
                y = y.view(-1)

                # ------------------------------------------------
                # FORWARD
                #
                # logits:
                # [B, 3]
                # ------------------------------------------------
                logits = model(x)
                if epoch == start_epoch and batch_idx == 0:
                    print("\n========== FIRST BATCH DEBUG ==========")
                    print("Labels:", y.detach().cpu().numpy())
                    print("Logits:")
                    print(logits.detach().cpu().numpy())

                    probs = torch.softmax(logits, dim=1)

                    print("Probabilities:")
                    print(probs.detach().cpu().numpy())

                    print(
                        "Logit range:",
                        float(logits.min()),
                        "to",
                        float(logits.max()),
                    )
                    print("=======================================\n")

                if logits.ndim != 2:

                    raise RuntimeError(
                        f"Expected classification logits "
                        f"[B,C], got "
                        f"{tuple(logits.shape)}"
                    )

                if logits.shape[0] != y.shape[0]:

                    raise RuntimeError(
                        f"Batch mismatch: logits batch="
                        f"{logits.shape[0]}, "
                        f"labels batch={y.shape[0]}"
                    )

                # ------------------------------------------------
                # CROSS-ENTROPY
                # ------------------------------------------------
                loss = loss_fn(
                    logits,
                    y
                )

                if not torch.isfinite(loss):

                    print(
                        f"[Train] Non-finite loss "
                        f"at batch {batch_idx}.",
                        flush=True,
                    )

                    optimizer.zero_grad(
                        set_to_none=True
                    )

                    continue

                # ------------------------------------------------
                # GRADIENT ACCUMULATION
                # ------------------------------------------------
                loss_scaled = (
                    loss / accum_steps
                )

                loss_scaled.backward()

                train_loss_sum += float(
                    loss.detach().cpu().item()
                )

                train_batches += 1

                # ------------------------------------------------
                # PREDICTIONS
                #
                # No softmax required for argmax.
                # ------------------------------------------------
                pred = torch.argmax(
                    logits,
                    dim=1,
                )

                train_true.extend(
                    y.detach()
                    .cpu()
                    .numpy()
                    .tolist()
                )

                train_pred.extend(
                    pred.detach()
                    .cpu()
                    .numpy()
                    .tolist()
                )

                # ------------------------------------------------
                # OPTIMIZER STEP
                # ------------------------------------------------
                do_step = (
                    ((batch_idx + 1) % accum_steps == 0)
                    or
                    ((batch_idx + 1) == len(train_loader))
                )

                if do_step:

                    if max_grad_norm is not None:

                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            max_grad_norm,
                        )

                    optimizer.step()

                    optimizer.zero_grad(
                        set_to_none=True
                    )

                    opt_steps += 1

            except Exception as e:

                print(
                    f"[Train] Batch {batch_idx} "
                    f"error: {e}",
                    flush=True,
                )

                optimizer.zero_grad(
                    set_to_none=True
                )

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                continue

        # ========================================================
        # TRAINING METRICS
        # ========================================================
        train_loss = (
            train_loss_sum
            / max(1, train_batches)
        )

        if len(train_true) > 0:

            train_accuracy = accuracy_score(
                train_true,
                train_pred,
            )

            train_balanced_acc = (
                balanced_accuracy_score(
                    train_true,
                    train_pred,
                )
            )

            train_f1 = f1_score(
                train_true,
                train_pred,
                average="macro",
                zero_division=0,
            )

            train_qwk = cohen_kappa_score(
                train_true,
                train_pred,
                weights="quadratic",
            )

            train_mae = mean_absolute_error(
                train_true,
                train_pred,
            )

        else:

            train_accuracy = float("nan")
            train_balanced_acc = float("nan")
            train_f1 = float("nan")
            train_qwk = float("nan")
            train_mae = float("nan")

        print(
            f"\n[TRAIN] "
            f"Loss={train_loss:.6f} | "
            f"Accuracy={train_accuracy:.4f} | "
            f"Balanced Acc={train_balanced_acc:.4f} | "
            f"Macro-F1={train_f1:.4f} | "
            f"QWK={train_qwk:.4f} | "
            f"MAE={train_mae:.4f} | "
            f"OptSteps={opt_steps}",
            flush=True,
        )

        # ========================================================
        # VALIDATION
        #
        # Whole volume -> 128³ patches -> classifier ->
        # average patch logits -> one prediction / subject
        # ========================================================
        model.eval()
 
        val_loss_sum = 0.0
        val_batches = 0

        val_true = []
        val_pred = []

        val_probabilities = []

        with torch.no_grad():

            for batch_idx, batch in enumerate(
                val_loader
            ):

                try:

                    x = batch["img"].to(
                        device,
                        non_blocking=True,
                    )

                    y = batch["label"].to(
                        device,
                        non_blocking=True,
                    ).long()

                    y = y.view(-1)

                    # --------------------------------------------
                    # WHOLE-VOLUME CLASSIFICATION
                    # --------------------------------------------
                    logits = model(x)

                    # --------------------------------------------
                    # LOSS
                    # --------------------------------------------
                    val_loss_t = loss_fn(
                        logits,
                        y
                    )

                    if torch.isfinite(
                        val_loss_t
                    ):

                        val_loss_sum += float(
                            val_loss_t
                            .detach()
                            .cpu()
                            .item()
                        )

                        val_batches += 1

                    # --------------------------------------------
                    # PROBABILITIES
                    # --------------------------------------------
                    probabilities = torch.softmax(
                        logits,
                        dim=1,
                    )

                    predictions = torch.argmax(
                        logits,
                        dim=1,
                    )

                    val_true.extend(
                        y.detach()
                        .cpu()
                        .numpy()
                        .tolist()
                    )

                    val_pred.extend(
                        predictions.detach()
                        .cpu()
                        .numpy()
                        .tolist()
                    )

                    val_probabilities.extend(
                        probabilities.detach()
                        .cpu()
                        .numpy()
                        .tolist()
                    )

                except Exception as e:

                    print(
                        f"[Val] Batch {batch_idx} "
                        f"error: {e}",
                        flush=True,
                    )

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    continue

        # ========================================================
        # VALIDATION METRICS
        # ========================================================
        # val_loss = (
        #     val_loss_sum
        #     / max(1, val_batches)
        # )
        if val_batches == 0:
            raise RuntimeError(
                "Validation failed: no valid batches."
            )

        val_loss = val_loss_sum / val_batches

        if len(val_true) > 0:

            val_accuracy = accuracy_score(
                val_true,
                val_pred,
            )

            val_balanced_acc = (
                balanced_accuracy_score(
                    val_true,
                    val_pred,
                )
            )

            val_f1 = f1_score(
                val_true,
                val_pred,
                average="macro",
                zero_division=0,
            )

            val_qwk = cohen_kappa_score(
                val_true,
                val_pred,
                weights="quadratic",
            )

            val_mae = mean_absolute_error(
                val_true,
                val_pred,
            )

            val_cm = confusion_matrix(
                val_true,
                val_pred,
                labels=[0, 1, 2],
            )

        else:

            val_accuracy = float("nan")
            val_balanced_acc = float("nan")
            val_f1 = float("nan")
            val_qwk = float("nan")
            val_mae = float("nan")

            val_cm = np.zeros(
                (3, 3),
                dtype=int,
            )

        print(
            f"\n[VAL] "
            f"Loss={val_loss:.6f} | "
            f"Accuracy={val_accuracy:.4f} | "
            f"Balanced Acc={val_balanced_acc:.4f} | "
            f"Macro-F1={val_f1:.4f} | "
            f"QWK={val_qwk:.4f} | "
            f"MAE={val_mae:.4f}",
            flush=True,
        )

        print(
            "\nValidation confusion matrix "
            "(rows=true, columns=pred):",
            flush=True,
        )

        print(
            val_cm,
            flush=True,
        )

        # ========================================================
        # TRACK CURVES
        # ========================================================
        epochs_list.append(
            epoch
        )

        train_losses.append(
            float(train_loss)
        )

        val_losses.append(
            float(val_loss)
        )

        train_qwk_scores.append(
            float(train_qwk)
        )

        val_qwk_scores.append(
            float(val_qwk)
        )

        train_f1_scores.append(
            float(train_f1)
        )

        val_f1_scores.append(
            float(val_f1)
        )

        val_balanced_acc_scores.append(
            float(val_balanced_acc)
        )

        # ========================================================
        # LOSS PLOT
        # ========================================================
        plt.figure(
            figsize=(10, 6)
        )

        plt.plot(
            epochs_list,
            train_losses,
            label="Train Loss",
            linewidth=2,
        )

        plt.plot(
            epochs_list,
            val_losses,
            label="Validation Loss",
            linewidth=2,
        )

        plt.xlabel("Epoch")
        plt.ylabel("Cross-Entropy Loss")

        plt.title(
            "Training and Validation Loss"
        )

        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            os.path.join(
                directory_name,
                "loss_curves.png",
            ),
            dpi=150,
            bbox_inches="tight",
        )

        plt.close()

        # ========================================================
        # CLASSIFICATION METRICS PLOT
        # ========================================================
        plt.figure(
            figsize=(10, 6)
        )

        plt.plot(
            epochs_list,
            val_qwk_scores,
            label="Validation QWK",
            linewidth=2,
        )

        plt.plot(
            epochs_list,
            val_f1_scores,
            label="Validation Macro-F1",
            linewidth=2,
        )

        plt.plot(
            epochs_list,
            val_balanced_acc_scores,
            label="Validation Balanced Accuracy",
            linewidth=2,
        )

        plt.xlabel("Epoch")
        plt.ylabel("Score")

        plt.title(
            "Validation Classification Metrics"
        )

        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            os.path.join(
                directory_name,
                "classification_metrics.png",
            ),
            dpi=150,
            bbox_inches="tight",
        )

        plt.close()

        # ========================================================
        # W&B
        # ========================================================
        _wb_log(
            {
                "epoch": epoch,

                "lr":
                    optimizer.param_groups[0]["lr"],

                "train/loss":
                    float(train_loss),

                "train/accuracy":
                    float(train_accuracy),

                "train/balanced_accuracy":
                    float(train_balanced_acc),

                "train/macro_f1":
                    float(train_f1),

                "train/qwk":
                    float(train_qwk),

                "train/mae":
                    float(train_mae),

                "val/loss":
                    float(val_loss),

                "val/accuracy":
                    float(val_accuracy),

                "val/balanced_accuracy":
                    float(val_balanced_acc),

                "val/macro_f1":
                    float(val_f1),

                "val/qwk":
                    float(val_qwk),

                "val/mae":
                    float(val_mae),

                "train/effective_batch_size":
                    int(effective_batch_size),

                "train/physical_batch_size":
                    int(physical_bs),

                "train/accum_steps":
                    int(accum_steps),
            }
        )

        # ========================================================
        # SCHEDULER
        # ========================================================
        if scheduler is not None:

            try:

                scheduler.step()

            except Exception as e:

                print(
                    f"[Scheduler] step error: {e}",
                    flush=True,
                )

        # ========================================================
        # PREPARE STATE DICTIONARY
        # ========================================================
        model_to_save = (
            model.module
            if hasattr(model, "module")
            else model
        )

        model_state = (
            model_to_save.state_dict()
        )

        scheduler_state = (
            scheduler.state_dict()
            if scheduler is not None
            else None
        )

        # ========================================================
        # SAVE BEST MODEL BY HIGHEST VALIDATION QWK
        # ========================================================
        if (
            np.isfinite(val_qwk)
            and val_qwk > best_qwk
        ):

            best_qwk = float(
                val_qwk
            )

            torch.save(
                {
                    "epoch": epoch,

                    "model_state_dict":
                        model_state,

                    "optimizer_state_dict":
                        optimizer.state_dict(),

                    "scheduler_state_dict":
                        scheduler_state,

                    "val_loss":
                        float(val_loss),

                    "val_qwk":
                        float(val_qwk),

                    "val_macro_f1":
                        float(val_f1),

                    "val_balanced_accuracy":
                        float(val_balanced_acc),

                    "val_accuracy":
                        float(val_accuracy),

                    "val_mae":
                        float(val_mae),

                    "best_qwk":
                        float(best_qwk),

                    "grad_accum": {
                        "effective_batch_size":
                            int(effective_batch_size),

                        "physical_bs":
                            int(physical_bs),

                        "accum_steps":
                            int(accum_steps),
                    },
                },
                best_model_path,
            )

            print(
                f"\n✅ Best model saved at epoch "
                f"{epoch} | "
                f"Validation QWK={best_qwk:.4f}",
                flush=True,
            )
        # ========================================================
        # UPDATE EARLY STOPPING
        # ========================================================



        early_stopping(
            val_loss=val_loss,
            epoch=epoch
        )
        # ========================================================
        # SAVE LAST MODEL
        # ========================================================
        torch.save(
            {
                "epoch": epoch,

                "model_state_dict":
                    model_state,

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "scheduler_state_dict":
                    scheduler_state,

                "val_loss":
                    float(val_loss),

                "val_qwk":
                    float(val_qwk),

                "val_macro_f1":
                    float(val_f1),

                "val_balanced_accuracy":
                    float(val_balanced_acc),

                "val_accuracy":
                    float(val_accuracy),

                "val_mae":
                    float(val_mae),

                "best_qwk":
                    float(best_qwk),
                # ========================================================
                # EARLY STOPPING STATE
                # ========================================================

                "early_stopping_state": {
                    "best_loss": early_stopping.best_loss,
                    "best_epoch": early_stopping.best_epoch,
                    "counter": early_stopping.counter,
                },

                "train_losses":
                    train_losses,

                "val_losses":
                    val_losses,

                "train_qwk_scores":
                    train_qwk_scores,

                "val_qwk_scores":
                    val_qwk_scores,

                "train_f1_scores":
                    train_f1_scores,

                "val_f1_scores":
                    val_f1_scores,

                "epochs_list":
                    epochs_list,
            },
            last_model_path,
        )

        print(
            f"💾 Last model saved: "
            f"{last_model_path}",
            flush=True,
        )


        # ========================================================
        # EARLY STOPPING CHECK
        # ========================================================

        if early_stopping.early_stop:

            print(
                f"\n[EarlyStopping] Training stopped at epoch {epoch}",
                flush=True,
            )

            print(
                f"[EarlyStopping] Best validation loss: "
                f"{early_stopping.best_loss:.6f} "
                f"at epoch {early_stopping.best_epoch}",
                flush=True,
            )

            break

    print(
        "\nTraining complete.",
        flush=True,
    )

    return best_qwk
    
@torch.no_grad()
def test(
    test_loader,
    model,
    directory_name,
    test_csv=None,
):

    # ============================================================
    # DEVICE
    # ============================================================
    device = next(
        model.parameters()
    ).device

    # ============================================================
    # RESULTS DIRECTORY
    # ============================================================
    results_dir = os.path.join(
        directory_name,
        "test_results"
    )

    os.makedirs(
        results_dir,
        exist_ok=True,
    )

    # ============================================================
    # LOAD BEST MODEL
    # ============================================================
    best_model_path = os.path.join(
        directory_name,
        "best_model.pth"
    )

    if os.path.exists(
        best_model_path
    ):

        print(
            f"\n[Test] Loading best model:\n"
            f"{best_model_path}",
            flush=True,
        )

        checkpoint = torch.load(
            best_model_path,
            map_location=device,
        )

        if (
            isinstance(checkpoint, dict)
            and "model_state_dict" in checkpoint
        ):

            state_dict = checkpoint[
                "model_state_dict"
            ]

        elif (
            isinstance(checkpoint, dict)
            and "state_dict" in checkpoint
        ):

            state_dict = checkpoint[
                "state_dict"
            ]

        else:

            state_dict = checkpoint

        # --------------------------------------------------------
        # Remove DataParallel prefix if necessary
        # --------------------------------------------------------
        cleaned_state_dict = {}

        for key, value in state_dict.items():

            if key.startswith("module."):
                key = key[len("module."):]

            cleaned_state_dict[key] = value

        model_to_load = (
            model.module
            if hasattr(model, "module")
            else model
        )

        model_to_load.load_state_dict(
            cleaned_state_dict,
            strict=True,
        )

        print(
            "✅ Best Fazekas classification model loaded.",
            flush=True,
        )

    else:

        print(
            "\n⚠️ best_model.pth not found. "
            "Testing the current model.",
            flush=True,
        )

    model.eval()

    # ============================================================
    # LOSS
    # ============================================================
    loss_fn = nn.CrossEntropyLoss()

    # ============================================================
    # STORAGE
    # ============================================================
    all_true = []
    all_pred = []
    all_probabilities = []
    all_subject_ids = []

    test_loss_sum = 0.0
    test_batches = 0

    # ============================================================
    # TEST LOOP
    # ============================================================
    for batch_idx, batch in enumerate(
        test_loader
    ):

        try:

            # ----------------------------------------------------
            # Whole-volume T1w + FLAIR
            # ----------------------------------------------------
            x = batch["img"].to(
                device,
                non_blocking=True,
            )

            # ----------------------------------------------------
            # True Fazekas score
            # ----------------------------------------------------
            y = batch["label"].to(
                device,
                non_blocking=True,
            ).long()

            y = y.view(-1)

            # ----------------------------------------------------
            # SUBJECT IDs
            # ----------------------------------------------------
            subject_ids = batch[
                "subject_id"
            ]

            if isinstance(
                subject_ids,
                str
            ):
                subject_ids = [
                    subject_ids
                ]

            # ----------------------------------------------------
            # WHOLE-VOLUME CLASSIFICATION
            #
            # Full MRI
            #    ↓
            # 128³ patches
            #    ↓
            # classifier
            #    ↓
            # average patch logits
            #    ↓
            # subject-level logits
            # ----------------------------------------------------
            logits = model(x)

            # ----------------------------------------------------
            # LOSS
            # ----------------------------------------------------
            loss = loss_fn(
                logits,
                y
            )

            if torch.isfinite(loss):

                test_loss_sum += float(
                    loss.detach()
                    .cpu()
                    .item()
                )

                test_batches += 1

            # ----------------------------------------------------
            # SOFTMAX
            #
            # Here we DO use softmax because we want probabilities.
            # ----------------------------------------------------
            probabilities = torch.softmax(
                logits,
                dim=1,
            )

            predictions = torch.argmax(
                logits,
                dim=1,
            )

            # ----------------------------------------------------
            # STORE
            # ----------------------------------------------------
            true_np = (
                y.detach()
                .cpu()
                .numpy()
            )

            pred_np = (
                predictions.detach()
                .cpu()
                .numpy()
            )

            prob_np = (
                probabilities.detach()
                .cpu()
                .numpy()
            )

            all_true.extend(
                true_np.tolist()
            )

            all_pred.extend(
                pred_np.tolist()
            )

            all_probabilities.extend(
                prob_np.tolist()
            )

            all_subject_ids.extend(
                [
                    str(s)
                    for s in subject_ids
                ]
            )

            # ----------------------------------------------------
            # PRINT SUBJECT RESULTS
            # ----------------------------------------------------
            for i in range(
                len(true_np)
            ):

                print(
                    f"[Test] "
                    f"Subject={subject_ids[i]} | "
                    f"True={true_np[i]} | "
                    f"Pred={pred_np[i]} | "
                    f"P0={prob_np[i][0]:.4f} | "
                    f"P1={prob_np[i][1]:.4f} | "
                    f"P2={prob_np[i][2]:.4f}",
                    flush=True,
                )

        except Exception as e:

            print(
                f"[Test] Batch {batch_idx} "
                f"error: {e}",
                flush=True,
            )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            continue

    # ============================================================
    # CHECK TEST RESULTS
    # ============================================================
    if len(all_true) == 0:

        raise RuntimeError(
            "No test subjects were successfully evaluated."
        )

    # ============================================================
    # OVERALL METRICS
    # ============================================================
    avg_test_loss = (
        test_loss_sum
        / max(1, test_batches)
    )

    test_accuracy = accuracy_score(
        all_true,
        all_pred,
    )

    test_balanced_accuracy = (
        balanced_accuracy_score(
            all_true,
            all_pred,
        )
    )

    test_macro_f1 = f1_score(
        all_true,
        all_pred,
        average="macro",
        zero_division=0,
    )

    test_qwk = cohen_kappa_score(
        all_true,
        all_pred,
        weights="quadratic",
    )

    test_mae = mean_absolute_error(
        all_true,
        all_pred,
    )

    test_cm = confusion_matrix(
        all_true,
        all_pred,
        labels=[0, 1, 2],
    )

    # ============================================================
    # PER-SUBJECT RESULTS
    # ============================================================
    probabilities_np = np.asarray(
        all_probabilities
    )

    case_metrics_df = pd.DataFrame(
        {
            "SubjectID":
                all_subject_ids,

            "True_Fazekas":
                all_true,

            "Predicted_Fazekas":
                all_pred,

            "Probability_Class_0":
                probabilities_np[:, 0],

            "Probability_Class_1":
                probabilities_np[:, 1],

            "Probability_Class_2":
                probabilities_np[:, 2],

            # Ordinal absolute error
            "Absolute_Error":
                np.abs(
                    np.asarray(all_true)
                    -
                    np.asarray(all_pred)
                ),
        }
    )

    # ============================================================
    # SAVE SUBJECT RESULTS
    # ============================================================
    case_metrics_csv = os.path.join(
        results_dir,
        "test_subject_predictions.csv"
    )

    case_metrics_df.to_csv(
        case_metrics_csv,
        index=False,
    )

    # ============================================================
    # OVERALL METRICS DATAFRAME
    # ============================================================
    overall_metrics_df = pd.DataFrame(
        [
            {
                "Cross_Entropy_Loss":
                    avg_test_loss,

                "Accuracy":
                    test_accuracy,

                "Balanced_Accuracy":
                    test_balanced_accuracy,

                "Macro_F1":
                    test_macro_f1,

                "Quadratic_Weighted_Kappa":
                    test_qwk,

                "MAE":
                    test_mae,

                "Number_of_Test_Subjects":
                    len(all_true),
            }
        ]
    )

    overall_metrics_csv = os.path.join(
        results_dir,
        "test_overall_metrics.csv"
    )

    overall_metrics_df.to_csv(
        overall_metrics_csv,
        index=False,
    )

    # ============================================================
    # SAVE CONFUSION MATRIX AS CSV
    # ============================================================
    confusion_df = pd.DataFrame(
        test_cm,
        index=[
            "True_0",
            "True_1",
            "True_2",
        ],
        columns=[
            "Pred_0",
            "Pred_1",
            "Pred_2",
        ],
    )

    confusion_csv = os.path.join(
        results_dir,
        "confusion_matrix.csv"
    )

    confusion_df.to_csv(
        confusion_csv
    )

    # ============================================================
    # CONFUSION MATRIX FIGURE
    # ============================================================
    plt.figure(
        figsize=(7, 6)
    )

    plt.imshow(
        test_cm
    )

    plt.title(
        "Fazekas Test Confusion Matrix"
    )

    plt.xlabel(
        "Predicted Fazekas Score"
    )

    plt.ylabel(
        "True Fazekas Score"
    )

    plt.xticks(
        [0, 1, 2],
        ["0", "1", "2"],
    )

    plt.yticks(
        [0, 1, 2],
        ["0", "1", "2"],
    )

    # Add counts
    for i in range(3):
        for j in range(3):

            plt.text(
                j,
                i,
                str(test_cm[i, j]),
                ha="center",
                va="center",
            )

    plt.tight_layout()

    confusion_plot = os.path.join(
        results_dir,
        "confusion_matrix.png"
    )

    plt.savefig(
        confusion_plot,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()

    # ============================================================
    # W&B
    # ============================================================
    _wb_log(
        {
            "test/loss":
                float(avg_test_loss),

            "test/accuracy":
                float(test_accuracy),

            "test/balanced_accuracy":
                float(test_balanced_accuracy),

            "test/macro_f1":
                float(test_macro_f1),

            "test/qwk":
                float(test_qwk),

            "test/mae":
                float(test_mae),

            "test/num_subjects":
                int(len(all_true)),
        }
    )

    if getattr(
        wandb,
        "run",
        None
    ) is not None:

        try:

            _wb_log(
                {
                    "test/predictions":
                        wandb.Table(
                            dataframe=
                            case_metrics_df
                        ),

                    "test/overall_metrics":
                        wandb.Table(
                            dataframe=
                            overall_metrics_df
                        ),
                }
            )

        except Exception as e:

            print(
                f"[wandb] Table logging skipped: "
                f"{e}",
                flush=True,
            )

    # ============================================================
    # PRINT SUMMARY
    # ============================================================
    print(
        "\n"
        "================ TEST SUMMARY ================",
        flush=True,
    )

    print(
        f"Cross-Entropy Loss:      "
        f"{avg_test_loss:.6f}",
        flush=True,
    )

    print(
        f"Accuracy:                "
        f"{test_accuracy:.4f}",
        flush=True,
    )

    print(
        f"Balanced Accuracy:       "
        f"{test_balanced_accuracy:.4f}",
        flush=True,
    )

    print(
        f"Macro-F1:                "
        f"{test_macro_f1:.4f}",
        flush=True,
    )

    print(
        f"Quadratic Weighted Kappa:"
        f" {test_qwk:.4f}",
        flush=True,
    )

    print(
        f"MAE:                     "
        f"{test_mae:.4f}",
        flush=True,
    )

    print(
        f"Number of subjects:      "
        f"{len(all_true)}",
        flush=True,
    )

    print(
        "\nConfusion Matrix:",
        flush=True,
    )

    print(
        test_cm,
        flush=True,
    )

    print(
        f"\nSubject predictions: "
        f"{case_metrics_csv}",
        flush=True,
    )

    print(
        f"Overall metrics:     "
        f"{overall_metrics_csv}",
        flush=True,
    )

    print(
        f"Confusion matrix:    "
        f"{confusion_csv}",
        flush=True,
    )

    print(
        "==============================================",
        flush=True,
    )

    return (
        case_metrics_df,
        overall_metrics_df,
    )


# -----------------------------
# Config utilities
# -----------------------------
def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

# -----------------------------
# Factory helpers
# -----------------------------
def make_optimizer(model, cfg_opt: dict):
    name = cfg_opt.get("name", "Adam")
    lr = float(cfg_opt.get("lr", 1e-3))
    wd = float(cfg_opt.get("weight_decay", 0.0))

    if name.lower() == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif name.lower() == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    else:
        raise ValueError(f"Unsupported optimizer: {name}")


def make_scheduler(optimizer, cfg_sch: dict):
    name = cfg_sch.get("name", "StepLR")
    if name.lower() == "steplr":
        step_size = int(cfg_sch.get("step_size", 120))
        gamma = float(cfg_sch.get("gamma", 0.6))
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    elif name.lower() == "cosineannealinglr":
        tmax = int(cfg_sch.get("t_max", 300))
        eta_min = float(cfg_sch.get("eta_min", 0.0))
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tmax, eta_min=eta_min)
    else:
        raise ValueError(f"Unsupported scheduler: {name}")

class SwinUNETRClassifier(nn.Module):
    """
    Fazekas classifier using multi-scale spatial features from the
    complete encoder side of the original SwinUNETR.

    Encoder representations used:
        encoder1  -> 24 channels
        encoder2  -> 24 channels
        encoder3  -> 48 channels
        encoder4  -> 96 channels
        encoder10 -> 384 channels

    Each representation is independently reduced to a 2x2x2 spatial
    grid using AdaptiveAvgPool3d.

    Therefore:

        encoder1:   24 x 2 x 2 x 2 =  192
        encoder2:   24 x 2 x 2 x 2 =  192
        encoder3:   48 x 2 x 2 x 2 =  384
        encoder4:   96 x 2 x 2 x 2 =  768
        encoder10: 384 x 2 x 2 x 2 = 3072
                                      ----
                                      4608 total features

    Classification head:

        4608
          ↓
        Linear(4608, 64)
          ↓
        ReLU
          ↓
        Dropout
          ↓
        Linear(64, num_classes)

    This retains coarse spatial information while substantially reducing
    the capacity of the classification head compared with the previous
    10368 -> 256 classifier.
    """

    def __init__(
        self,
        backbone,
        num_classes=3,
        hidden_dim=64,
        dropout=0.3,
    ):
        super().__init__()

        self.backbone = backbone

        # ============================================================
        # MULTI-SCALE SPATIAL POOLING
        # ============================================================
        #
        # Every encoder feature map, regardless of its original
        # spatial dimensions, is reduced to:
        #
        #       [B, C, 2, 2, 2]
        #
        # Unlike global average pooling (1x1x1), this retains coarse
        # spatial information.
        #
        self.pool = nn.AdaptiveAvgPool3d(
            output_size=(2, 2, 2)
        )

        # ============================================================
        # NUMBER OF FEATURES AFTER CONCATENATION
        # ============================================================

        encoder_channels = (
            24
            + 24
            + 48
            + 96
            + 384
        )

        # 576 channels x 8 spatial positions = 4608
        classifier_input_dim = (
            encoder_channels
            * 2
            * 2
            * 2
        )

        # ============================================================
        # COMPACT CLASSIFICATION HEAD
        # ============================================================

        self.fc1 = nn.Linear(
            classifier_input_dim,
            hidden_dim
        )

        self.relu = nn.ReLU(
            inplace=True
        )

        self.dropout = nn.Dropout(
            p=dropout
        )

        self.fc2 = nn.Linear(
            hidden_dim,
            num_classes
        )

    def extract_features(self, x_in):

        # ============================================================
        # SWIN TRANSFORMER
        # ============================================================

        hidden_states_out = self.backbone.swinViT(
            x_in,
            self.backbone.normalize
        )

        # ============================================================
        # COMPLETE ORIGINAL ENCODER SIDE
        # ============================================================

        # ------------------------------------------------------------
        # Encoder level 0
        # ------------------------------------------------------------
        # Original image -> convolutional encoder
        #
        # Expected channels: 24
        #
        enc0 = self.backbone.encoder1(
            x_in
        )

        # ------------------------------------------------------------
        # Encoder level 1
        # ------------------------------------------------------------
        # First Swin representation -> convolutional encoder
        #
        # Expected channels: 24
        #
        enc1 = self.backbone.encoder2(
            hidden_states_out[0]
        )

        # ------------------------------------------------------------
        # Encoder level 2
        # ------------------------------------------------------------
        #
        # Expected channels: 48
        #
        enc2 = self.backbone.encoder3(
            hidden_states_out[1]
        )

        # ------------------------------------------------------------
        # Encoder level 3
        # ------------------------------------------------------------
        #
        # Expected channels: 96
        #
        enc3 = self.backbone.encoder4(
            hidden_states_out[2]
        )

        # ------------------------------------------------------------
        # Deepest encoder / bottleneck
        # ------------------------------------------------------------
        #
        # Expected channels: 384
        #
        enc4 = self.backbone.encoder10(
            hidden_states_out[4]
        )

        # ============================================================
        # MULTI-SCALE SPATIAL FEATURE EXTRACTION
        # ============================================================

        # Each encoder representation:
        #
        # [B, C, D, H, W]
        #
        #           ↓ AdaptiveAvgPool3d((2,2,2))
        #
        # [B, C, 2, 2, 2]
        #
        #           ↓ flatten
        #
        # [B, C*8]

        f0 = self.pool(enc0)
        f0 = torch.flatten(
            f0,
            start_dim=1
        )

        f1 = self.pool(enc1)
        f1 = torch.flatten(
            f1,
            start_dim=1
        )

        f2 = self.pool(enc2)
        f2 = torch.flatten(
            f2,
            start_dim=1
        )

        f3 = self.pool(enc3)
        f3 = torch.flatten(
            f3,
            start_dim=1
        )

        f4 = self.pool(enc4)
        f4 = torch.flatten(
            f4,
            start_dim=1
        )

        # ============================================================
        # CONCATENATE ALL ENCODER LEVELS
        # ============================================================
        #
        # f0: [B,  192]
        # f1: [B,  192]
        # f2: [B,  384]
        # f3: [B,  768]
        # f4: [B, 3072]
        #
        #             ↓ concatenate along feature dimension
        #
        # features: [B, 4608]
        #

        features = torch.cat(
            [
                f0,
                f1,
                f2,
                f3,
                f4,
            ],
            dim=1
        )

        return features

    def forward(self, x_in):

        # ============================================================
        # EXTRACT MULTI-SCALE ENCODER FEATURES
        # ============================================================

        x = self.extract_features(
            x_in
        )

        # Expected:
        # [B, 4608]

        # ============================================================
        # CLASSIFICATION HEAD
        # ============================================================

        x = self.fc1(
            x
        )

        # [B, 4608] -> [B, 64]

        x = self.relu(
            x
        )

        x = self.dropout(
            x
        )

        x = self.fc2(
            x
        )

        # [B, 64] -> [B, 3]
        #
        # Raw logits:
        #   x[:, 0] = Fazekas 0
        #   x[:, 1] = Fazekas 1
        #   x[:, 2] = Fazekas 2
        #
        # Do NOT apply softmax here because CrossEntropyLoss expects
        # raw logits.

        return x

def test_fixed_feature_memorization(
    model,
    train_loader,
    device,
    epochs=1000,
):

    print(
        "\n"
        "============================================================\n"
        "FIXED FEATURE MEMORIZATION TEST\n"
        "============================================================"
    )

    # Handle DataParallel if necessary
    m = (
        model.module
        if hasattr(model, "module")
        else model
    )

    # ============================================================
    # 1. EXTRACT FEATURES ONCE
    # ============================================================

    m.eval()

    all_features = []
    all_labels = []
    all_subjects = []

    with torch.no_grad():

        for batch in train_loader:

            images = batch["img"].to(device)

            labels = (
                batch["label"]
                .to(device)
                .long()
                .view(-1)
            )

            features = m.extract_features(
                images
            )

            all_features.append(
                features.detach().cpu()
            )

            all_labels.append(
                labels.detach().cpu()
            )

            all_subjects.extend(
                list(batch["subject_id"])
            )

    # Combine all 12 subjects
    features = torch.cat(
        all_features,
        dim=0
    ).to(device)

    labels = torch.cat(
        all_labels,
        dim=0
    ).to(device)


    # ============================================================
    # 2. CHECK THE EXTRACTED DATA
    # ============================================================

    print("\n========== FIXED FEATURES ==========")

    print(
        "Feature matrix shape:",
        tuple(features.shape)
    )

    print(
        "Labels:",
        labels.detach().cpu().tolist()
    )

    print(
        "Subjects:",
        all_subjects
    )

    print(
        "Feature min:",
        features.min().item()
    )

    print(
        "Feature max:",
        features.max().item()
    )

    print(
        "Feature mean:",
        features.mean().item()
    )

    print(
        "Feature std:",
        features.std().item()
    )

    print(
        "Any NaN:",
        torch.isnan(features).any().item()
    )

    print(
        "Any Inf:",
        torch.isinf(features).any().item()
    )

    # Check whether different subjects actually have
    # different feature vectors
    pairwise_distances = torch.cdist(
        features,
        features
    )

    nonzero_distances = pairwise_distances[
        pairwise_distances > 0
    ]

    if nonzero_distances.numel() > 0:

        print(
            "Minimum non-zero pairwise distance:",
            nonzero_distances.min().item()
        )

        print(
            "Maximum pairwise distance:",
            nonzero_distances.max().item()
        )

    print("====================================\n")

    # ============================================================
    # FEATURE SIMILARITY DEBUG
    # ============================================================

    features_normalized = F.normalize(
        features,
        p=2,
        dim=1
    )

    cosine_similarity = (
        features_normalized
        @ features_normalized.T
    )

    print("\n========== COSINE SIMILARITY ==========")

    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):

            print(
                f"{all_subjects[i]} "
                f"(class {labels[i].item()}) "
                f"vs "
                f"{all_subjects[j]} "
                f"(class {labels[j].item()}): "
                f"{cosine_similarity[i, j].item():.6f}"
            )

    print("========================================\n")
    # ============================================================
    # 3. CREATE A COMPLETELY NEW SMALL CLASSIFIER
    # ============================================================

    classifier = nn.Sequential(
        nn.Linear(
            features.shape[1],
            256
        ),
        nn.ReLU(),
        nn.Linear(
            256,
            3
        ),
    ).to(device)


    # ============================================================
    # 4. NEW OPTIMIZER
    # ============================================================

    optimizer = torch.optim.Adam(
        classifier.parameters(),
        lr=1e-3,
        weight_decay=0.0,
    )

    criterion = nn.CrossEntropyLoss()


    # ============================================================
    # 5. TRAIN ON THE EXACT SAME 12 VECTORS
    # ============================================================

    print(
        "Training a fresh MLP on the same "
        "12 fixed feature vectors...\n"
    )

    for epoch in range(1, epochs + 1):

        classifier.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = classifier(
            features
        )

        loss = criterion(
            logits,
            labels
        )

        loss.backward()

        optimizer.step()

        # --------------------------------------------
        # Evaluate AFTER the parameter update
        # --------------------------------------------
        classifier.eval()

        with torch.no_grad():

            logits_eval = classifier(
                features
            )

            predictions = torch.argmax(
                logits_eval,
                dim=1
            )

            accuracy = (
                predictions == labels
            ).float().mean().item()

            eval_loss = criterion(
                logits_eval,
                labels
            ).item()

        if (
            epoch == 1
            or epoch % 10 == 0
            or accuracy == 1.0
        ):

            print(
                f"[Fixed Features] "
                f"Epoch {epoch:03d} | "
                f"Loss={eval_loss:.6f} | "
                f"Accuracy={accuracy:.4f}"
            )

        # Once it clearly memorizes, no reason to continue.
        if (
            accuracy == 1.0
            and eval_loss < 0.05
        ):

            print(
                "\nSUCCESS: the MLP memorized "
                "all 12 fixed feature vectors."
            )

            break


    # ============================================================
    # 6. FINAL RESULTS
    # ============================================================

    classifier.eval()

    with torch.no_grad():

        final_logits = classifier(
            features
        )

        final_predictions = torch.argmax(
            final_logits,
            dim=1
        )

        final_probabilities = torch.softmax(
            final_logits,
            dim=1
        )

    print(
        "\n========== FINAL FIXED-FEATURE RESULT =========="
    )

    for subject, true, pred, prob in zip(
        all_subjects,
        labels.detach().cpu().tolist(),
        final_predictions.detach().cpu().tolist(),
        final_probabilities.detach().cpu().tolist(),
    ):

        print(
            f"{subject} | "
            f"True={true} | "
            f"Pred={pred} | "
            f"P={np.round(prob, 4)}"
        )

    print(
        "================================================\n"
    )
# -----------------------------
# Main
# -----------------------------
def main(cfg: dict):

    # ============================================================
    # 1. OUTPUT DIRECTORY
    # ============================================================
    directory_name = cfg["run"]["directory_name"]
    os.makedirs(directory_name, exist_ok=True)
    directory_name = os.path.abspath(directory_name)

    checkpoint_path = os.path.join(
        directory_name,
        "best_model.pth"
    )

    last_model_path = os.path.join(
        directory_name,
        "last_model.pth"
    )

    training_results_dir = os.path.join(
        directory_name,
        "training"
    )

    os.makedirs(training_results_dir, exist_ok=True)

    print(
        f"[checkpoints] Will save here:\n"
        f"  best: {checkpoint_path}\n"
        f"  last: {last_model_path}"
    )

    # ============================================================
    # 2. DEVICE
    # ============================================================
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    # ============================================================
    # 3. DATA
    # ============================================================
    data_root = cfg["data"]["data_root"]

    matched_csv = os.path.join(
        data_root,
        cfg["data"]["matched_csv_name"]
    )

    train_samples_total = cfg["data"].get(
        "train_samples_total",
        None
    )

    if train_samples_total is not None:
        train_samples_total = int(train_samples_total)

    (
        ds_train,
        train_loader,
        ds_val,
        val_loader,
        ds_test,
        test_loader,
    ) = load_data(

        directory_name=directory_name,
        full_data_path=matched_csv,

        # Validation subjects per Fazekas class
        val_samples_class0=int(
            cfg["data"].get("val_samples_class0", 10)
        ),
        val_samples_class1=int(
            cfg["data"].get("val_samples_class1", 10)
        ),
        val_samples_class2=int(
            cfg["data"].get("val_samples_class2", 10)
        ),

        # Test subjects per Fazekas class
        test_samples_class0=int(
            cfg["data"].get("test_samples_class0", 10)
        ),
        test_samples_class1=int(
            cfg["data"].get("test_samples_class1", 10)
        ),
        test_samples_class2=int(
            cfg["data"].get("test_samples_class2", 5)
        ),

        train_samples_total=train_samples_total,

        num_workers=int(
            cfg["data"].get("num_workers", 0)
        ),

        batch_size=int(
            cfg["data"].get("batch_size", 2)
        ),

        cache_rate=float(
            cfg["data"].get("cache_rate", 1.0)
        ),

        seed=int(
            cfg["run"].get("seed", 42)
        ),
    )
    train_csv = os.path.join(
        directory_name,
        "train_set.csv"
    )

    val_csv = os.path.join(
        directory_name,
        "val_set.csv"
    )

    test_csv = os.path.join(
        directory_name,
        "test_set.csv"
    )
    # ============================================================
    # 4. CHECK TRAINING BATCH
    # ============================================================

    _peek_batch(
        "TRAIN",
        train_loader
    )
    # ============================================================
    # 5. CREATE SwinUNETR BACKBONE
    # ============================================================
    in_channels = int(
        cfg["model"].get("in_channels", 2)
    )

    num_classes = int(
        cfg["run"].get("num_classes", 3)
    )

    backbone = SwinUNETR(
        in_channels=in_channels,

        # This output belongs to the unused segmentation decoder.
        # The classifier uses only backbone.swinViT.
        out_channels=num_classes,

        use_checkpoint=bool(
            cfg["model"].get(
                "use_checkpoint",
                True
            )
        ),
    )

    # ============================================================
    # 6. CREATE FAZEKAS CLASSIFIER
    # ============================================================
    # model = SwinUNETRClassifier(
    #     backbone=backbone,
    #     num_classes=num_classes,
    # ).to(device)
    model = SwinUNETRClassifier(
        backbone=backbone,
        num_classes=cfg["run"]["num_classes"],
        hidden_dim=cfg["model"]["hidden_dim"],
        dropout=cfg["model"]["dropout"],
    )

    model = model.to(device)
# ============================================================
# 7. VERIFY INPUT AND SWIN FEATURE SHAPES
# ============================================================
    #
    sample_batch = next(iter(train_loader))

    sample_x = sample_batch["img"][:1].to(device)



    print(
        f"Initialization input shape: "
        f"{tuple(sample_x.shape)}"
    )

    inspect_swin_shapes(
    model,
    sample_x,
    )
    model.eval()

    with torch.no_grad():
        sample_logits = model(sample_x)

    print(
        f"Classifier output shape: "
        f"{tuple(sample_logits.shape)}"
    )

    model.train()

    # DEBUG: FIXED-FEATURE MEMORIZATION TEST
    # ============================================================
    # test_fixed_feature_memorization(
    #     model=model,
    #     train_loader=train_loader,
    #     device=device,
    #     epochs=1000,
    # )

    # Stop here during this diagnostic.
    # Normal training will NOT run.
    #return
    # ============================================================
    # 8. OPTIONAL MULTI-GPU
    # ============================================================
    if (
        bool(cfg["model"].get("multi_gpu", True))
        and torch.cuda.device_count() > 1
    ):
        print(
            f"Using {torch.cuda.device_count()} GPUs"
        )

        model = torch.nn.DataParallel(model)

    # ============================================================
    # 9. OPTIMIZER
    # ============================================================
    optimizer = make_optimizer(
        model,
        cfg["optimizer"]
    )

    # ============================================================
    # 10. SCHEDULER
    # ============================================================
    scheduler = make_scheduler(
        optimizer,
        cfg["scheduler"]
    )

    max_epochs = int(
        cfg["run"].get("max_epochs", 300)
    )

    print(
        "Learning rate:",
        cfg["optimizer"]["lr"]
    )

    # ============================================================
    # 11. RESUME OR WARM START
    # ============================================================

    ws = cfg.get("warm_start", {}) or {}

    pretrained_model_path = (
        ws.get("ckpt")
        if bool(ws.get("do_warm_start", False))
        else None
    )
    
    (
        model,
        optimizer,
        scheduler,
        start_epoch,
        last_val_loss,
        last_val_qwk,
        best_qwk,
        early_stopping_state,
    ) = load_last_model(

        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        directory_name=directory_name,
        pretrained_model_path=pretrained_model_path,
        device=device,
    )

    print(
        f"\nStarting epoch: {start_epoch}\n"
        f"Last validation loss: {last_val_loss:.4f}\n"
        f"Last validation QWK: {last_val_qwk:.4f}\n"
        f"Best validation QWK: {best_qwk:.4f}"
    )

    # ============================================================
    # 12. TRAINING STRATEGY
    # ============================================================
    training_strategy = (
        cfg.get("training", {})
        .get("training_strategy", None)
    )

    strategy_schedule = (
        cfg.get("training", {})
        .get("strategy_schedule", None)
    )

    # ============================================================
    # 13. TRAIN
    # ============================================================
    train(
        train_loader=train_loader,
        train_csv=train_csv,
        val_loader=val_loader,

        model=model,
        optimizer=optimizer,
        scheduler=scheduler,

        max_epochs=max_epochs,
        directory_name=directory_name,

        start_epoch=start_epoch,
        best_qwk=best_qwk,

        training_strategy=training_strategy,
        strategy_schedule=strategy_schedule,
        early_stopping_state=early_stopping_state
    )
    # ============================================================
    # 14. TEST
    # ============================================================
    test(
        test_loader=test_loader,
        model=model,
        directory_name=directory_name,
        test_csv=test_csv,
    )
    print("\nAll done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    # Auto-fill: if wandb.project is null, set it to directory_name
    if cfg.get("wandb", {}).get("project", None) in (None, "null"):
        cfg["wandb"]["project"] = cfg["run"]["directory_name"]



    # W&B init
    wb = cfg.get("wandb", {}) or {}
    if wb.get("enabled", True):
        if wandb.run is None:
            wandb.init(
                project=wb["project"],
                name=wb.get("run_name", None),
                mode=wb.get("mode", "offline"),
                config=cfg,  # logs full config
                settings=wandb.Settings(start_method="offline" if wb.get("mode", "offline") == "offline" else "thread"),
            )

    main(cfg)