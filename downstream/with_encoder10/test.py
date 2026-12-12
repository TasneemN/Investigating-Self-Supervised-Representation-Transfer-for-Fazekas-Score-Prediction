# """Standalone Fazekas test + multi-layer 3D Grad-CAM + Integrated Gradients, using the original training data split,
# mask-based crop, test transforms, and SwinUNETRClassifier definitions.

# Example:
# python fazekas_test_gradcam_multiscale_ig.py --config config.yaml --ig-steps 16

# Requires: torch, monai, nibabel, matplotlib, pandas, scikit-learn, pyyaml.
# No training or W&B needed. Test samples are selected with the original load_data.
# """
# import os, argparse, csv, json
# from pathlib import Path
# import numpy as np
# import pandas as pd
# import nibabel as nib
# import yaml
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, cohen_kappa_score, mean_absolute_error
# from monai.data import CacheDataset, ThreadDataLoader, list_data_collate
# from monai.transforms import Compose, LoadImaged, ScaleIntensityd, SpatialPadd, ConcatItemsd, DeleteItemsd, EnsureTyped, MapTransform
# from monai.networks.nets import SwinUNETR
# import matplotlib
# matplotlib.use('Agg')
# import matplotlib.pyplot as plt

# class CropAroundBrainMaskd(MapTransform):
#     def __init__(
#         self,
#         keys=("t1w", "t2f", "mask"),
#         mask_key="mask",
#         spatial_size=(192, 192, 192),
#         margin=0,
#     ):
#         super().__init__(keys)

#         self.mask_key = mask_key
#         self.spatial_size = np.asarray(spatial_size, dtype=int)
#         self.margin = margin

#     def __call__(self, data):
#         d = dict(data)
#         mask = d[self.mask_key]

#         # Expected shape: [C, H, W, D]
#         mask_array = mask.detach().cpu().numpy()
#         image_shape = np.array(mask_array.shape[1:])

#         if np.any(image_shape < self.spatial_size):
#             raise ValueError(
#                 f"Image shape {image_shape.tolist()} is smaller than "
#                 f"crop size {self.spatial_size.tolist()}. "
#                 "Apply SpatialPadd before this transform."
#             )

#         foreground = np.any(mask_array > 0, axis=0)
#         coords = np.where(foreground)

#         if len(coords[0]) == 0:
#             raise ValueError("Brain mask is empty.")

#         bbox_start = np.array([c.min() for c in coords])
#         bbox_end = np.array([c.max() + 1 for c in coords])
#         bbox_size = bbox_end - bbox_start

#         # Allow brain removal only when the brain itself exceeds the crop.
#         allow_partial_crop = bool(
#             np.any(bbox_size > self.spatial_size)
#         )

#         required_size = bbox_size + 2 * self.margin

#         if (
#             not allow_partial_crop
#             and np.any(required_size > self.spatial_size)
#         ):
#             raise ValueError(
#                 f"Brain bounding box {bbox_size.tolist()} fits, "
#                 f"but margin={self.margin} does not fit inside "
#                 f"{self.spatial_size.tolist()}."
#             )

#         center = (bbox_start + bbox_end) // 2
#         crop_start = center - self.spatial_size // 2

#         crop_start = np.maximum(crop_start, 0)
#         crop_start = np.minimum(
#             crop_start,
#             image_shape - self.spatial_size,
#         )

#         crop_end = crop_start + self.spatial_size

#         if not allow_partial_crop:
#             if (
#                 np.any(bbox_start - crop_start < self.margin)
#                 or np.any(crop_end - bbox_end < self.margin)
#             ):
#                 raise ValueError(
#                     "Crop cannot preserve the requested brain margin."
#                 )

#         # Get original file paths before cropping.
#         paths = {}

#         for key in self.keys:
#             image = d[key]
#             metadata = getattr(image, "meta", {}) or {}
#             legacy_metadata = d.get(f"{key}_meta_dict", {}) or {}

#             paths[key] = metadata.get(
#                 "filename_or_obj",
#                 legacy_metadata.get(
#                     "filename_or_obj", "Path unavailable"
#                 ),
#             )

#         # Apply the identical crop to every modality and the mask.
#         for key in self.keys:
#             image = d[key]

#             if tuple(image.shape[1:]) != tuple(image_shape):
#                 raise ValueError(
#                     f"{key} has spatial shape {tuple(image.shape[1:])}, "
#                     f"but the mask has shape {tuple(image_shape)}."
#                 )

#             d[key] = image[
#                 :,
#                 int(crop_start[0]):int(crop_end[0]),
#                 int(crop_start[1]):int(crop_end[1]),
#                 int(crop_start[2]):int(crop_end[2]),
#             ]

#         original_voxels = int(
#             torch.count_nonzero(mask > 0).item()
#         )
#         cropped_voxels = int(
#             torch.count_nonzero(d[self.mask_key] > 0).item()
#         )
#         removed_voxels = original_voxels - cropped_voxels

#         if allow_partial_crop:
#             removed_percent = (
#                 100.0 * removed_voxels / original_voxels
#             )

#             message = [
#                 "\n[WARNING: PARTIAL BRAIN CROP]",
#                 f"Brain bounding box: {bbox_size.tolist()}",
#                 f"Crop size: {self.spatial_size.tolist()}",
#                 (
#                     f"Removed mask voxels: {removed_voxels} "
#                     f"({removed_percent:.2f}%)"
#                 ),
#             ]

#             for key, path in paths.items():
#                 message.append(f"{key}: {path}")

#             print("\n".join(message) + "\n", flush=True)

#         elif removed_voxels != 0:
#             raise ValueError(
#                 "Unexpected removal of brain foreground voxels: "
#                 f"original={original_voxels}, "
#                 f"cropped={cropped_voxels}."
#             )

#         return d



# # Exact deterministic test transform from the training code.
# test_transforms = Compose([
#     LoadImaged(keys=["img", "flair", "mask"], ensure_channel_first=True),
#     ScaleIntensityd(keys=["img", "flair"], minv=0.0, maxv=1.0),
#     SpatialPadd(keys=["img", "flair", "mask"], spatial_size=(192, 192, 192)),
#     CropAroundBrainMaskd(keys=["img", "flair", "mask"], mask_key="mask", spatial_size=(192, 192, 192), margin=0),
#     ConcatItemsd(keys=["img", "flair"], name="img", dim=0),
#     DeleteItemsd(keys=["flair"]),
#     EnsureTyped(keys=["img"], track_meta=True),
# ])
# # The standalone program never accesses train/validation images; this function
# # reconstructs the original split using the same logic and seed.
# train_transforms = test_transforms
# val_transforms = test_transforms

# def load_data(
#     directory_name,
#     full_data_path,

#     # Validation subjects per Fazekas class
#     val_samples_class0=10,
#     val_samples_class1=10,
#     val_samples_class2=10,

#     # Test subjects per Fazekas class
#     test_samples_class0=10,
#     test_samples_class1=10,
#     test_samples_class2=5,

#     # None = use the entire remaining training pool
#     train_samples_total=None,

#     train_transforms=train_transforms,
#     val_transforms=val_transforms,
#     test_transforms=test_transforms,

#     cache_rate=1.0,
#     num_workers=0,
#     batch_size=2,
#     seed=42,
# ):
#     """
#     Fazekas classification dataloader.

#     Splitting strategy
#     ------------------
#     1. Reserve fixed validation and test subjects per class.
#     2. Randomize subjects reproducibly within each class.
#     3. Build one nested training ordering:
#        - Phase A: select classes 0, 1, 2 equally.
#        - Phase B: once balancing cannot continue, allocate
#          additional subjects according to the remaining
#          class distribution.
#     4. Select the first train_samples_total subjects.

#     Guarantees
#     ----------
#     - Fixed validation/test splits for the same seed and CSV.
#     - Nested training subsets across different sizes.
#     - Maximum class balance before proportional expansion.
#     - No SubjectID overlap between train, val, and test.
#     - Reproducible subject selection.

#     Returns
#     -------
#     ds_train, train_loader,
#     ds_val, val_loader,
#     ds_test, test_loader
#     """

#     import os
#     import numpy as np
#     import pandas as pd

#     from monai.data import CacheDataset, ThreadDataLoader
#     from monai.data import list_data_collate

#     # ============================================================
#     # 1. LOAD AND VALIDATE CSV
#     # ============================================================

#     df = pd.read_csv(full_data_path)

#     required_columns = {
#         "SubjectID",
#         "PVWMH_original",
#         "t1w",
#         "flair",
#         "mask"
#     }

#     missing_columns = required_columns - set(df.columns)

#     if missing_columns:
#         raise ValueError(
#             f"Missing required CSV columns: "
#             f"{sorted(missing_columns)}"
#         )

#     df = df.dropna(
#         subset=list(required_columns)
#     ).copy()

#     df["SubjectID"] = (
#         df["SubjectID"].astype(str).str.strip()
#     )

#     df["t1w"] = (
#         df["t1w"].astype(str).str.strip()
#     )

#     df["flair"] = (
#         df["flair"].astype(str).str.strip()
#     )

#     df["mask"] = (
#         df["mask"].astype(str).str.strip()
#     )
#     # Validate labels before converting to integers.
#     labels_numeric = pd.to_numeric(
#         df["PVWMH_original"],
#         errors="coerce",
#     )

#     valid_labels = labels_numeric.isin([0, 1, 2])

#     if not valid_labels.all():
#         invalid = df.loc[
#             ~valid_labels, "PVWMH_original"
#         ].unique()

#         raise ValueError(
#             f"Invalid Fazekas labels: {invalid}"
#         )

#     df["PVWMH_original"] = (
#         labels_numeric.astype(int)
#     )

#     df = df.reset_index(drop=True)

#     # ============================================================
#     # 2. CHECK THAT MRI FILES EXIST
#     # ============================================================

#     valid_paths = (
#         df["t1w"].apply(os.path.isfile)
#         &
#         df["flair"].apply(os.path.isfile)
#         &
#         df["mask"].apply(os.path.isfile)
#     )

#     missing_files = df.loc[
#         ~valid_paths,
#         ["SubjectID", "t1w", "flair", "mask"],
#     ]

#     if not missing_files.empty:

#         print(
#             f"\n[Data] Excluding "
#             f"{len(missing_files)} rows with missing MRI files.",
#             flush=True,
#         )

#         print(
#             missing_files.to_string(index=False),
#             flush=True,
#         )

#     df = (
#         df.loc[valid_paths]
#         .copy()
#         .reset_index(drop=True)
#     )

#     if df.empty:
#         raise ValueError(
#             "No subjects with valid T1w and FLAIR files."
#         )

#     # ============================================================
#     # 3. CHECK SUBJECT UNIQUENESS
#     # ============================================================

#     duplicates = df[
#         df["SubjectID"].duplicated(keep=False)
#     ]

#     if not duplicates.empty:

#         print(
#             duplicates[
#                 ["SubjectID", "PVWMH_original"]
#             ].to_string(index=False)
#         )

#         raise ValueError(
#             "Duplicate SubjectID values detected. "
#             "Expected one row per subject."
#         )

#     # ============================================================
#     # 4. VALIDATE CLASS DISTRIBUTION
#     # ============================================================

#     classes = [0, 1, 2]

#     found_classes = set(
#         df["PVWMH_original"].unique()
#     )

#     if found_classes != set(classes):
#         raise ValueError(
#             f"Expected classes {classes}; "
#             f"found {sorted(found_classes)}."
#         )

#     print(
#         "\n========== FULL FAZEKAS DATASET ==========",
#         flush=True,
#     )

#     print(
#         df["PVWMH_original"]
#         .value_counts()
#         .reindex(classes, fill_value=0),
#         flush=True,
#     )

#     print(
#         f"Total subjects: {len(df)}",
#         flush=True,
#     )

#     # ============================================================
#     # 5. DEFINE FIXED VALIDATION AND TEST COUNTS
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

#     for cls in classes:

#         if val_counts[cls] < 0 or test_counts[cls] < 0:
#             raise ValueError(
#                 f"Negative split count for class {cls}."
#             )

#     # ============================================================
#     # 6. FIXED CLASS-WISE TRAIN / VAL / TEST SPLIT
#     # ============================================================

#     train_parts = []
#     val_parts = []
#     test_parts = []

#     for cls in classes:

#         class_df = (
#             df[df["PVWMH_original"] == cls]
#             .copy()
#             .reset_index(drop=True)
#         )

#         # Deterministic random selection within each class.
#         # This is independent of train_samples_total.
#         class_df = class_df.sample(
#             frac=1.0,
#             random_state=seed,
#         ).reset_index(drop=True)

#         n_test = test_counts[cls]
#         n_val = val_counts[cls]

#         n_reserved = n_test + n_val

#         if len(class_df) < n_reserved:

#             raise ValueError(
#                 f"Class {cls} has {len(class_df)} subjects, "
#                 f"but requires {n_test} test and "
#                 f"{n_val} validation subjects."
#             )

#         test_cls = class_df.iloc[
#             :n_test
#         ].copy()

#         val_cls = class_df.iloc[
#             n_test:n_reserved
#         ].copy()

#         train_cls = class_df.iloc[
#             n_reserved:
#         ].copy()

#         test_parts.append(test_cls)
#         val_parts.append(val_cls)
#         train_parts.append(train_cls)

#     train_pool_df = pd.concat(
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

#     print(
#         "\n========== AVAILABLE TRAINING POOL ==========",
#         flush=True,
#     )

#     print(
#         train_pool_df["PVWMH_original"]
#         .value_counts()
#         .reindex(classes, fill_value=0),
#         flush=True,
#     )

#     print(
#         f"Total available: {len(train_pool_df)}",
#         flush=True,
#     )

#     # ============================================================
#     # 7. BUILD FIXED RANDOM ORDER WITHIN EACH CLASS
#     # ============================================================

#     ordered_classes = {}

#     for cls in classes:

#         cls_df = train_pool_df[
#             train_pool_df["PVWMH_original"] == cls
#         ]

#         ordered_classes[cls] = (
#             cls_df.sample(
#                 frac=1.0,
#                 random_state=seed + 1000 + cls,
#             )
#             .reset_index(drop=True)
#         )

#     available_counts = {
#         cls: len(ordered_classes[cls])
#         for cls in classes
#     }

#     # ============================================================
#     # 8. PHASE A: MAXIMUM BALANCED TRAINING SET
#     # ============================================================

#     # Example:
#     # Available: 73 / 90 / 19
#     # Balanced limit: 19 subjects per class
#     # Maximum balanced total: 57

#     min_class_count = min(
#         available_counts.values()
#     )

#     max_balanced_total = (
#         min_class_count * len(classes)
#     )

#     # Store subject selections as (class, position).
#     # This creates one master ordering for all subset sizes.
#     nested_indices = []

#     selected_counts = {
#         cls: 0 for cls in classes
#     }

#     for position in range(min_class_count):

#         for cls in classes:

#             nested_indices.append(
#                 (cls, position)
#             )

#             selected_counts[cls] += 1

#     print(
#         "\n========== BALANCED PHASE ==========",
#         flush=True,
#     )

#     print(
#         f"Subjects per class: {min_class_count}",
#         flush=True,
#     )

#     print(
#         f"Maximum balanced size: "
#         f"{max_balanced_total}",
#         flush=True,
#     )

#     # ============================================================
#     # 9. PHASE B: PROPORTIONAL EXPANSION
#     # ============================================================

#     # After the balanced phase, allocate new subjects
#     # in proportion to the remaining class counts.
#     #
#     # Example:
#     # Original training pool: 73 / 90 / 19
#     # Already selected:       19 / 19 / 19
#     # Remaining:              54 / 71 / 0
#     #
#     # Additional subjects are allocated approximately
#     # 54:71 between classes 0 and 1.
#     #
#     # A largest-deficit allocation rule is used so
#     # that every prefix remains nested and approaches
#     # the target remaining distribution.

#     remaining_capacity = {
#         cls: available_counts[cls] - min_class_count
#         for cls in classes
#     }

#     total_remaining = sum(
#         remaining_capacity.values()
#     )

#     additional_counts = {
#         cls: 0 for cls in classes
#     }

#     for step in range(total_remaining):

#         # Number of additional subjects after this step.
#         target_total = step + 1

#         eligible_classes = [
#             cls for cls in classes
#             if additional_counts[cls]
#             < remaining_capacity[cls]
#         ]

#         if not eligible_classes:
#             raise RuntimeError(
#                 "No eligible class remains during "
#                 "nested training selection."
#             )

#         # Ideal proportional allocation at this step
#         # minus the number already allocated.
#         def allocation_deficit(cls):

#             ideal_count = (
#                 target_total
#                 * remaining_capacity[cls]
#                 / total_remaining
#             )

#             return (
#                 ideal_count - additional_counts[cls]
#             )

#         # Deterministic tie-breaking by class index.
#         chosen_class = max(
#             eligible_classes,
#             key=lambda cls: (
#                 allocation_deficit(cls),
#                 -cls,
#             ),
#         )

#         position = selected_counts[chosen_class]

#         nested_indices.append(
#             (chosen_class, position)
#         )

#         selected_counts[chosen_class] += 1
#         additional_counts[chosen_class] += 1

#     # ============================================================
#     # 10. MATERIALIZE COMPLETE NESTED TRAINING ORDER
#     # ============================================================

#     nested_rows = []

#     for cls, position in nested_indices:

#         selected_row = (
#             ordered_classes[cls]
#             .iloc[[position]]
#         )

#         nested_rows.append(selected_row)

#     nested_train_df = pd.concat(
#         nested_rows,
#         ignore_index=True,
#     )

#     if len(nested_train_df) != len(train_pool_df):

#         raise RuntimeError(
#             "Nested training order does not contain "
#             "all available training subjects."
#         )

#     if nested_train_df["SubjectID"].duplicated().any():

#         raise RuntimeError(
#             "Duplicate subjects in nested training order."
#         )

#     if set(nested_train_df["SubjectID"]) != set(
#         train_pool_df["SubjectID"]
#     ):

#         raise RuntimeError(
#             "Nested training ordering is missing subjects."
#         )

#     # ============================================================
#     # 11. SELECT REQUESTED TRAINING SIZE
#     # ============================================================

#     if train_samples_total is None:

#         train_samples_total = len(nested_train_df)

#     else:

#         train_samples_total = int(
#             train_samples_total
#         )

#     if not (
#         1 <= train_samples_total <= len(nested_train_df)
#     ):

#         raise ValueError(
#             f"train_samples_total must be between "
#             f"1 and {len(nested_train_df)}. "
#             f"Received {train_samples_total}."
#         )

#     # Critical:
#     # Always select a prefix of the same master order.
#     # This guarantees nesting.
#     train_df = (
#         nested_train_df
#         .iloc[:train_samples_total]
#         .copy()
#         .reset_index(drop=True)
#     )

#     # ============================================================
#     # 12. SHUFFLE FINAL SPLITS
#     # ============================================================

#     # Shuffling changes row order, not subject membership.
#     # Therefore, it does not break nesting.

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
#     ), "Train/validation subject overlap detected."

#     assert train_subjects.isdisjoint(
#         test_subjects
#     ), "Train/test subject overlap detected."

#     assert val_subjects.isdisjoint(
#         test_subjects
#     ), "Validation/test subject overlap detected."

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
#         .reindex(classes, fill_value=0),
#         flush=True,
#     )

#     print(
#         f"\nValidation: {len(val_df)}",
#         flush=True,
#     )

#     print(
#         val_df["PVWMH_original"]
#         .value_counts()
#         .reindex(classes, fill_value=0),
#         flush=True,
#     )

#     print(
#         f"\nTest: {len(test_df)}",
#         flush=True,
#     )

#     print(
#         test_df["PVWMH_original"]
#         .value_counts()
#         .reindex(classes, fill_value=0),
#         flush=True,
#     )

#     print(
#         f"\nBalanced training limit: "
#         f"{max_balanced_total}",
#         flush=True,
#     )

#     print(
#         "=========================================",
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

#     cols = [
#         "SubjectID",
#         "PVWMH_original",
#         "Age",
#         "Sex",
#         "t1w",
#         "flair",
#     ]

#     cols = [
#         col for col in cols
#         if col in df.columns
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

#     print(f"Train: {train_csv}", flush=True)
#     print(f"Val:   {val_csv}", flush=True)
#     print(f"Test:  {test_csv}", flush=True)

#     # ============================================================
#     # 16. CONVERT DATAFRAMES TO MONAI DICTIONARIES
#     # ============================================================

#     def _to_monai_list(frame):

#         records = []

#         for _, row in frame.iterrows():

#             records.append(
#                 {
#                     "img": row["t1w"],
#                     "flair": row["flair"],
#                     "mask": row["mask"],
#                     "label": int(
#                         row["PVWMH_original"]
#                     ),
#                     "subject_id": str(
#                         row["SubjectID"]
#                     ),
#                 }
#             )

#         return records

#     train_files = _to_monai_list(train_df)
#     val_files = _to_monai_list(val_df)
#     test_files = _to_monai_list(test_df)

#     ds_test = CacheDataset(data=test_files, transform=test_transforms,
#                            cache_rate=cache_rate, num_workers=num_workers)
#     test_loader = ThreadDataLoader(ds_test, batch_size=1, shuffle=False,
#                                    num_workers=num_workers, collate_fn=list_data_collate)
#     print(f"[Split] Test: {len(ds_test)} subjects; train/val not loaded")
#     return ds_test, test_loader


# class SwinUNETRClassifier(nn.Module):
#     """
#     Fazekas classifier using multi-scale spatial features from the
#     complete encoder side of the original SwinUNETR.

#     Encoder representations used:
#         encoder1  -> 24 channels
#         encoder2  -> 24 channels
#         encoder3  -> 48 channels
#         encoder4  -> 96 channels
#         encoder10 -> 384 channels

#     Each representation is independently reduced to a 2x2x2 spatial
#     grid using AdaptiveAvgPool3d.

#     Therefore:

#         encoder1:   24 x 2 x 2 x 2 =  192
#         encoder2:   24 x 2 x 2 x 2 =  192
#         encoder3:   48 x 2 x 2 x 2 =  384
#         encoder4:   96 x 2 x 2 x 2 =  768
#         encoder10: 384 x 2 x 2 x 2 = 3072
#                                       ----
#                                       4608 total features

#     Classification head:

#         4608
#           ↓
#         Linear(4608, 64)
#           ↓
#         ReLU
#           ↓
#         Dropout
#           ↓
#         Linear(64, num_classes)

#     This retains coarse spatial information while substantially reducing
#     the capacity of the classification head compared with the previous
#     10368 -> 256 classifier.
#     """

#     def __init__(
#         self,
#         backbone,
#         num_classes=3,
#         hidden_dim=64,
#         dropout=0.3,
#     ):
#         super().__init__()

#         self.backbone = backbone

#         # ============================================================
#         # MULTI-SCALE SPATIAL POOLING
#         # ============================================================
#         #
#         # Every encoder feature map, regardless of its original
#         # spatial dimensions, is reduced to:
#         #
#         #       [B, C, 2, 2, 2]
#         #
#         # Unlike global average pooling (1x1x1), this retains coarse
#         # spatial information.
#         #
#         self.pool = nn.AdaptiveAvgPool3d(
#             output_size=(2, 2, 2)
#         )

#         # ============================================================
#         # NUMBER OF FEATURES AFTER CONCATENATION
#         # ============================================================

#         encoder_channels = (
#             24
#             + 24
#             + 48
#             + 96
#             + 384
#         )

#         # 576 channels x 8 spatial positions = 4608
#         classifier_input_dim = (
#             encoder_channels
#             * 2
#             * 2
#             * 2
#         )

#         # ============================================================
#         # COMPACT CLASSIFICATION HEAD
#         # ============================================================

#         self.fc1 = nn.Linear(
#             classifier_input_dim,
#             hidden_dim
#         )

#         self.relu = nn.ReLU(
#             inplace=True
#         )

#         self.dropout = nn.Dropout(
#             p=dropout
#         )

#         self.fc2 = nn.Linear(
#             hidden_dim,
#             num_classes
#         )

#     def extract_features(self, x_in):

#         # ============================================================
#         # SWIN TRANSFORMER
#         # ============================================================

#         hidden_states_out = self.backbone.swinViT(
#             x_in,
#             self.backbone.normalize
#         )

#         # ============================================================
#         # COMPLETE ORIGINAL ENCODER SIDE
#         # ============================================================

#         # ------------------------------------------------------------
#         # Encoder level 0
#         # ------------------------------------------------------------
#         # Original image -> convolutional encoder
#         #
#         # Expected channels: 24
#         #
#         enc0 = self.backbone.encoder1(
#             x_in
#         )

#         # ------------------------------------------------------------
#         # Encoder level 1
#         # ------------------------------------------------------------
#         # First Swin representation -> convolutional encoder
#         #
#         # Expected channels: 24
#         #
#         enc1 = self.backbone.encoder2(
#             hidden_states_out[0]
#         )

#         # ------------------------------------------------------------
#         # Encoder level 2
#         # ------------------------------------------------------------
#         #
#         # Expected channels: 48
#         #
#         enc2 = self.backbone.encoder3(
#             hidden_states_out[1]
#         )

#         # ------------------------------------------------------------
#         # Encoder level 3
#         # ------------------------------------------------------------
#         #
#         # Expected channels: 96
#         #
#         enc3 = self.backbone.encoder4(
#             hidden_states_out[2]
#         )

#         # ------------------------------------------------------------
#         # Deepest encoder / bottleneck
#         # ------------------------------------------------------------
#         #
#         # Expected channels: 384
#         #
#         enc4 = self.backbone.encoder10(
#             hidden_states_out[4]
#         )

#         # ============================================================
#         # MULTI-SCALE SPATIAL FEATURE EXTRACTION
#         # ============================================================

#         # Each encoder representation:
#         #
#         # [B, C, D, H, W]
#         #
#         #           ↓ AdaptiveAvgPool3d((2,2,2))
#         #
#         # [B, C, 2, 2, 2]
#         #
#         #           ↓ flatten
#         #
#         # [B, C*8]

#         f0 = self.pool(enc0)
#         f0 = torch.flatten(
#             f0,
#             start_dim=1
#         )

#         f1 = self.pool(enc1)
#         f1 = torch.flatten(
#             f1,
#             start_dim=1
#         )

#         f2 = self.pool(enc2)
#         f2 = torch.flatten(
#             f2,
#             start_dim=1
#         )

#         f3 = self.pool(enc3)
#         f3 = torch.flatten(
#             f3,
#             start_dim=1
#         )

#         f4 = self.pool(enc4)
#         f4 = torch.flatten(
#             f4,
#             start_dim=1
#         )

#         # ============================================================
#         # CONCATENATE ALL ENCODER LEVELS
#         # ============================================================
#         #
#         # f0: [B,  192]
#         # f1: [B,  192]
#         # f2: [B,  384]
#         # f3: [B,  768]
#         # f4: [B, 3072]
#         #
#         #             ↓ concatenate along feature dimension
#         #
#         # features: [B, 4608]
#         #

#         features = torch.cat(
#             [
#                 f0,
#                 f1,
#                 f2,
#                 f3,
#                 f4,
#             ],
#             dim=1
#         )

#         return features

#     def forward(self, x_in):

#         # ============================================================
#         # EXTRACT MULTI-SCALE ENCODER FEATURES
#         # ============================================================

#         x = self.extract_features(
#             x_in
#         )

#         # Expected:
#         # [B, 4608]

#         # ============================================================
#         # CLASSIFICATION HEAD
#         # ============================================================

#         x = self.fc1(
#             x
#         )

#         # [B, 4608] -> [B, 64]

#         x = self.relu(
#             x
#         )

#         x = self.dropout(
#             x
#         )

#         x = self.fc2(
#             x
#         )

#         # [B, 64] -> [B, 3]
#         #
#         # Raw logits:
#         #   x[:, 0] = Fazekas 0
#         #   x[:, 1] = Fazekas 1
#         #   x[:, 2] = Fazekas 2
#         #
#         # Do NOT apply softmax here because CrossEntropyLoss expects
#         # raw logits.

#         return x



# LAYERS = ('encoder1', 'encoder2', 'encoder3', 'encoder4', 'encoder10')

# class MultiLayerGradCAM3D:
#     """Capture all five encoder feature maps in one forward/backward pass."""
#     def __init__(self, model):
#         self.model = model
#         self.activations = {}
#         self.gradients = {}
#         self.handles = []
#         for name in LAYERS:
#             layer = getattr(model.backbone, name)
#             self.handles.append(layer.register_forward_hook(self._forward_hook(name)))
#             self.handles.append(layer.register_full_backward_hook(self._backward_hook(name)))

#     def _forward_hook(self, name):
#         def hook(module, inputs, output):
#             if not isinstance(output, torch.Tensor) or output.ndim != 5:
#                 raise RuntimeError(f'{name}: expected [B,C,D,H,W]')
#             self.activations[name] = output.detach()
#         return hook

#     def _backward_hook(self, name):
#         def hook(module, grad_input, grad_output):
#             self.gradients[name] = grad_output[0].detach()
#         return hook

#     def __call__(self, x, target_class=None):
#         self.activations.clear()
#         self.gradients.clear()
#         self.model.zero_grad(set_to_none=True)
#         with torch.enable_grad():
#             logits = self.model(x)
#             pred = int(logits.argmax(1).item())
#             target = pred if target_class is None else int(target_class)
#             logits[0, target].backward()
#         maps = {}
#         for name in LAYERS:
#             if name not in self.activations or name not in self.gradients:
#                 raise RuntimeError(f'No Grad-CAM activation/gradient for {name}')
#             activation, grad = self.activations[name], self.gradients[name]
#             weights = grad.mean(dim=(2,3,4), keepdim=True)
#             cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
#             cam = F.interpolate(cam, size=x.shape[-3:], mode='trilinear', align_corners=False)
#             maps[name] = normalize_map(cam[0,0].float().cpu().numpy())
#         probs = torch.softmax(logits.detach(), 1)[0].cpu().numpy()
#         return maps, pred, target, probs

#     def close(self):
#         for handle in self.handles:
#             handle.remove()


# def normalize_map(array):
#     array = np.asarray(array, dtype=np.float32)
#     lo, hi = float(array.min()), float(array.max())
#     return (array - lo) / (hi - lo) if hi > lo else np.zeros_like(array)


# def integrated_gradients(model, x, target, steps=16):
#     """Full-network Integrated Gradients with a zero baseline.

#     Uses a trapezoidal Riemann approximation; runs one 3D volume per
#     forward/backward pass to avoid large GPU batches. Returns signed
#     attributions [2,D,H,W]. Zero baseline is a methodological choice.
#     """
#     if steps < 2:
#         raise ValueError('Integrated Gradients requires at least 2 steps')
#     baseline = torch.zeros_like(x)
#     delta = x - baseline
#     total_grad = torch.zeros_like(x)
#     for i in range(steps + 1):
#         alpha = i / steps
#         scaled = (baseline + alpha * delta).detach().requires_grad_(True)
#         with torch.enable_grad():
#             score = model(scaled)[0, target]
#             grad = torch.autograd.grad(score, scaled)[0]
#         weight = 0.5 if i in (0, steps) else 1.0
#         total_grad += weight * grad.detach()
#         del scaled, grad, score
#     result = delta * total_grad / steps
#     return result[0].detach().float().cpu().numpy()


# def save_nifti_voxel_space(array, path):
#     # Cropping in the original pipeline does not update spatial affine.
#     # Identity is deliberately labeled as CROPPED_VOXEL_SPACE, not native MRI.
#     nib.save(nib.Nifti1Image(np.asarray(array, dtype=np.float32), np.eye(4)), str(path))


# def save_overlay(x, cam, path, alpha=0.65, channel=1):
#     flair = x[0,channel].detach().cpu().float().numpy()
#     fig, axes = plt.subplots(1,3,figsize=(15,5))
#     for axis, ax in enumerate(axes):
#         idx = flair.shape[axis]//2
#         base = np.rot90(np.take(flair,idx,axis=axis))
#         heat = np.rot90(np.take(cam,idx,axis=axis))
#         ax.imshow(base, cmap='gray')
#         ax.imshow(heat, cmap='jet', vmin=0, vmax=1, alpha=np.clip(heat*alpha,0,1))
#         ax.set_title(f'Voxel axis {axis} | slice {idx}')
#         ax.axis('off')
#     fig.tight_layout()
#     fig.savefig(path,dpi=180,bbox_inches='tight')
#     plt.close(fig)


# def load_checkpoint(model, checkpoint_path, device):
#     if not Path(checkpoint_path).is_file():
#         raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')
#     checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
#     state = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint)) if isinstance(checkpoint,dict) else checkpoint
#     state = {k.removeprefix('module.'):v for k,v in state.items()}
#     model.load_state_dict(state, strict=True)
#     return model.to(device).eval()


# def test(test_loader, model, output_dir, target_mode='predicted', ig_steps=16,
#          combined_weights=None, skip_ig=False):
#     """Evaluate test set, export five Grad-CAMs, heuristic mean and T1/FLAIR IG."""
#     output_dir = Path(output_dir)
#     output_dir.mkdir(parents=True, exist_ok=True)
#     device = next(model.parameters()).device
#     records = []
#     if combined_weights is None:
#         combined_weights = np.ones(len(LAYERS), dtype=float) / len(LAYERS)
#     else:
#         combined_weights = np.asarray(combined_weights, dtype=float)
#         if len(combined_weights) != len(LAYERS) or np.any(combined_weights < 0) or combined_weights.sum() <= 0:
#             raise ValueError('Provide five nonnegative weights with positive sum')
#         combined_weights /= combined_weights.sum()
#     cam_engine = MultiLayerGradCAM3D(model)
#     try:
#         for index, batch in enumerate(test_loader):
#             x = batch['img'].to(device)
#             if x.shape[0] != 1 or x.shape[1] != 2:
#                 raise ValueError(f'Expected [1,2,D,H,W], got {tuple(x.shape)}')
#             true = int(batch['label'].reshape(-1)[0].item())
#             raw_id = batch['subject_id']
#             subject_id = str(raw_id[0] if isinstance(raw_id,(list,tuple)) else raw_id)
#             subject_id = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in subject_id)

#             # Export the exact two-channel input after all MONAI test transforms.
#             # Voxel-space affine matches the existing CAM/IG exports; it is not
#             # the original scanner affine after padding/cropping.
#             cropped_dir = output_dir / 'cropped_inputs'
#             cropped_dir.mkdir(parents=True, exist_ok=True)
#             for channel, modality in enumerate(('T1w', 'FLAIR')):
#                 cropped_path = cropped_dir / f'{index:03d}_{subject_id}_{modality}_cropped192_CROPPED_VOXEL_SPACE.nii.gz'
#                 if not cropped_path.exists():
#                     cropped_array = x[0, channel].detach().cpu().numpy()
#                     save_nifti_voxel_space(cropped_array, cropped_path)
#                     print(f'[Saved cropped input] {cropped_path}', flush=True)
#             target = true if target_mode == 'true' else None
#             maps, pred, cam_target, probs = cam_engine(x, target)
#             stem = f'{index:03d}_{subject_id}_class{cam_target}'
#             for name, cam in maps.items():
#                 save_nifti_voxel_space(cam, output_dir / f'{stem}_{name}_CAM_CROPPED_VOXEL_SPACE.nii.gz')
#                 save_overlay(x, cam, output_dir / f'{stem}_{name}_FLAIR_overlay.png')
#             # Equal-weight mean of per-layer *normalized* CAMs is illustrative,
#             # not a faithful attribution of the entire classifier.
#             combined = sum(float(w) * maps[name] for w, name in zip(combined_weights, LAYERS))
#             combined = normalize_map(combined)
#             save_nifti_voxel_space(combined, output_dir / f'{stem}_HEURISTIC_combined_CAM_CROPPED_VOXEL_SPACE.nii.gz')
#             save_overlay(x, combined, output_dir / f'{stem}_HEURISTIC_combined_FLAIR_overlay.png')
#             if not skip_ig:
#                 # Disable CAM hooks during repeated IG forward/backward passes.
#                 cam_engine.close()
#                 try:
#                     ig = integrated_gradients(model, x, cam_target, steps=ig_steps)
#                 finally:
#                     cam_engine = MultiLayerGradCAM3D(model)
#                 for channel, modality in enumerate(('T1w', 'FLAIR')):
#                     signed = ig[channel]
#                     magnitude = normalize_map(np.abs(signed))
#                     save_nifti_voxel_space(signed, output_dir / f'{stem}_{modality}_IG_SIGNED_CROPPED_VOXEL_SPACE.nii.gz')
#                     save_overlay(x, magnitude, output_dir / f'{stem}_{modality}_IG_magnitude_overlay.png',
#                                  channel=channel)
#             records.append({'subject_id':subject_id,'true':true,'pred':pred,
#                             'attribution_target':cam_target,'p0':float(probs[0]),
#                             'p1':float(probs[1]),'p2':float(probs[2])})
#             print(f'[{index+1}/{len(test_loader)}] {subject_id}: true={true}, pred={pred}, p={np.round(probs,3)}',flush=True)
#     finally:
#         cam_engine.close()
#     pd.DataFrame(records).to_csv(output_dir / 'test_predictions.csv',index=False)
#     if not records:
#         raise RuntimeError('Test loader produced no samples')
#     y_true=[r['true'] for r in records]
#     y_pred=[r['pred'] for r in records]
#     metrics={'n':len(records),'accuracy':accuracy_score(y_true,y_pred),
#              'balanced_accuracy':balanced_accuracy_score(y_true,y_pred),
#              'macro_f1':f1_score(y_true,y_pred,labels=[0,1,2],average='macro',zero_division=0),
#              'qwk':cohen_kappa_score(y_true,y_pred,labels=[0,1,2],weights='quadratic'),
#              'mae':mean_absolute_error(y_true,y_pred),
#              'confusion_matrix':confusion_matrix(y_true,y_pred,labels=[0,1,2]).tolist()}
#     (output_dir / 'test_metrics.json').write_text(json.dumps(metrics,indent=2))
#     print(json.dumps(metrics,indent=2))
#     return metrics


# def resolve_path(value, config_path):
#     """Resolve relative YAML paths relative to the config file's directory."""
#     path = Path(value).expanduser()
#     return path if path.is_absolute() else (Path(config_path).resolve().parent / path).resolve()


# def main():
#     parser = argparse.ArgumentParser(description='Standalone Fazekas test + multi-layer 3D Grad-CAM + IG')
#     parser.add_argument('--config', required=True, help='Training YAML with optional explainability section')
#     parser.add_argument('--checkpoint', default=None, help='Override explainability.checkpoint')
#     parser.add_argument('--output', default=None, help='Override explainability.output_dir')
#     parser.add_argument('--ig-steps', type=int, default=None, help='Override explainability.ig_steps')
#     parser.add_argument('--skip-ig', action='store_true', help='Disable Integrated Gradients')
#     parser.add_argument('--cam-weights', type=float, nargs=5, default=None)
#     parser.add_argument('--target', choices=['predicted', 'true'], default=None)
#     parser.add_argument('--cache-rate', type=float, default=None)
#     args = parser.parse_args()

#     cfg = yaml.safe_load(Path(args.config).read_text())
#     exp = cfg.get('explainability') or {}
#     # Resolve the experiment directory from the configured root first.
#     # Never silently ignore run.root_dir or depend on the script location.
#     run_name = Path(cfg['run']['directory_name']).expanduser()
#     root_setting = cfg['run'].get('root_dir')
#     if run_name.is_absolute():
#         run_dir = run_name.resolve()
#     elif root_setting:
#         run_dir = (resolve_path(root_setting, args.config) / run_name).resolve()
#     else:
#         # Convenience for runs launched from either the experiment directory
#         # or its parent, while retaining YAML-relative compatibility.
#         cwd = Path.cwd().resolve()
#         config_parent = Path(args.config).resolve().parent
#         candidates = [
#             cwd if cwd.name == run_name.name else cwd / run_name,
#             cwd.parent / run_name,
#             config_parent / run_name,
#         ]
#         run_dir = next((p for p in candidates if (p / 'best_model.pth').is_file()), candidates[0])
#     print(f'[Paths] cwd={Path.cwd()}')
#     print(f'[Paths] config={Path(args.config).resolve()}')
#     print(f'[Paths] experiment={run_dir}')
#     data_root = resolve_path(cfg['data']['data_root'], args.config)
#     csv_path = data_root / cfg['data']['matched_csv_name']
#     if not csv_path.is_file():
#         raise FileNotFoundError(f'Dataset CSV not found: {csv_path}')

#     # IMPORTANT: warm_start.ckpt is a pretraining checkpoint, not the trained
#     # Fazekas classification model. It must never be used for this test.
#     ckpt_setting = args.checkpoint or exp.get('checkpoint')
#     if ckpt_setting:
#         checkpoint = resolve_path(ckpt_setting, args.config)
#     else:
#         checkpoint = run_dir / 'best_model.pth'  # dynamic: <run.directory_name>/best_model.pth
#     if not checkpoint.is_file():
#         raise FileNotFoundError(
#             f'Fine-tuned Fazekas checkpoint not found: {checkpoint}\n'
#             'Check run.root_dir + run.directory_name, or pass --checkpoint. '
#             'warm_start.ckpt is not the fine-tuned classifier.')

#     output_setting = args.output or exp.get('output_dir')
#     output = resolve_path(output_setting, args.config) if output_setting else run_dir / 'gradcam_test'  # dynamic
#     output.mkdir(parents=True, exist_ok=True)
#     # load_data saves split CSVs under directory_name. Write these to the
#     # explainability output folder, NOT the training run directory.
#     split_dir = output / 'split_metadata'
#     split_dir.mkdir(parents=True, exist_ok=True)

#     cache_rate = args.cache_rate if args.cache_rate is not None else float(exp.get('cache_rate', 0.0))
#     ig_steps = args.ig_steps if args.ig_steps is not None else int(exp.get('ig_steps', 16))
#     target = args.target or exp.get('target', 'predicted')
#     if target not in ('predicted', 'true'):
#         raise ValueError('explainability.target must be predicted or true')
#     skip_ig = args.skip_ig or not bool(exp.get('integrated_gradients', True))
#     cam_weights = args.cam_weights if args.cam_weights is not None else exp.get('cam_weights')
#     if not skip_ig and ig_steps < 2:
#         raise ValueError('Integrated Gradients needs ig_steps >= 2')
#     if int(cfg['model'].get('in_channels', 2)) != 2:
#         raise ValueError('This visualization script expects T1w + FLAIR (model.in_channels: 2).')
#     if int(cfg['run'].get('num_classes', 3)) != 3:
#         raise ValueError('This evaluation script expects three Fazekas classes.')

#     _, test_loader = load_data(
#         directory_name=str(split_dir), full_data_path=str(csv_path),
#         val_samples_class0=int(cfg['data'].get('val_samples_class0', 10)),
#         val_samples_class1=int(cfg['data'].get('val_samples_class1', 10)),
#         val_samples_class2=int(cfg['data'].get('val_samples_class2', 10)),
#         test_samples_class0=int(cfg['data'].get('test_samples_class0', 10)),
#         test_samples_class1=int(cfg['data'].get('test_samples_class1', 10)),
#         test_samples_class2=int(cfg['data'].get('test_samples_class2', 5)),
#         train_samples_total=cfg['data'].get('train_samples_total'),
#         cache_rate=cache_rate, num_workers=int(cfg['data'].get('num_workers', 0)),
#         batch_size=1, seed=int(cfg['run'].get('seed', 42)))

#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     # Gradient-based explainability must NOT use activation checkpointing.
#     backbone = SwinUNETR(in_channels=2, out_channels=3, use_checkpoint=False)
#     model = SwinUNETRClassifier(
#         backbone=backbone, num_classes=3,
#         hidden_dim=int(cfg['model'].get('hidden_dim', 64)),
#         dropout=float(cfg['model'].get('dropout', 0.6)))
#     model = load_checkpoint(model, checkpoint, device)
#     print(f'Device: {device} | fine-tuned checkpoint: {checkpoint} | output: {output}', flush=True)
#     print(f'IG: {not skip_ig}, steps: {ig_steps}, CAM target: {target}', flush=True)
#     test(test_loader, model, output, target_mode=target, ig_steps=ig_steps,
#          combined_weights=cam_weights, skip_ig=skip_ig)


# if __name__ == '__main__':
#     main()
"""Standalone five-encoder Fazekas test + MONAI 3D Grad-CAM + Integrated Gradients, using the original training data split,
mask-based crop, test transforms, and SwinUNETRClassifier definitions.

Example:
python fazekas_test_gradcam_multiscale_ig.py --config config.yaml --ig-steps 16

Requires: torch, monai, nibabel, matplotlib, pandas, scikit-learn, pyyaml.
No training or W&B needed. Test samples are selected with the original load_data.
"""
import os, argparse, csv, json
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, cohen_kappa_score, mean_absolute_error
from monai.data import CacheDataset, ThreadDataLoader, list_data_collate
from monai.transforms import Compose, LoadImaged, ScaleIntensityd, SpatialPadd, ConcatItemsd, DeleteItemsd, EnsureTyped, MapTransform
from monai.networks.nets import SwinUNETR
from monai.inferers import SaliencyInferer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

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



# Exact deterministic test transform from the training code.
test_transforms = Compose([
    LoadImaged(keys=["img", "flair", "mask"], ensure_channel_first=True),
    ScaleIntensityd(keys=["img", "flair"], minv=0.0, maxv=1.0),
    SpatialPadd(keys=["img", "flair", "mask"], spatial_size=(192, 192, 192)),
    CropAroundBrainMaskd(keys=["img", "flair", "mask"], mask_key="mask", spatial_size=(192, 192, 192), margin=0),
    ConcatItemsd(keys=["img", "flair"], name="img", dim=0),
    DeleteItemsd(keys=["flair"]),
    EnsureTyped(keys=["img"], track_meta=True),
])
# The standalone program never accesses train/validation images; this function
# reconstructs the original split using the same logic and seed.
train_transforms = test_transforms
val_transforms = test_transforms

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

    ds_test = CacheDataset(data=test_files, transform=test_transforms,
                           cache_rate=cache_rate, num_workers=num_workers)
    test_loader = ThreadDataLoader(ds_test, batch_size=1, shuffle=False,
                                   num_workers=num_workers, collate_fn=list_data_collate)
    print(f"[Split] Test: {len(ds_test)} subjects; train/val not loaded")
    return ds_test, test_loader


# Original trained five-encoder classifier: retain this architecture unchanged.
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



LAYERS = ('encoder1', 'encoder2', 'encoder3', 'encoder4', 'encoder10')

class MultiLayerGradCAM3D:
    """MONAI SaliencyInferer, one target encoder per forward/backward pass."""
    def __init__(self, model, method='GradCAM'):
        self.model = model
        self.method = method

    def __call__(self, x, target_class=None):
        with torch.no_grad():
            logits = self.model(x)
            pred = int(logits.argmax(1).item())
            probs = torch.softmax(logits, 1)[0].cpu().numpy()
        target = pred if target_class is None else int(target_class)
        maps = {}
        for name in LAYERS:
            # SaliencyInferer constructs a CAM wrapper internally. Remove only
            # hooks added during this call to avoid accumulation across subjects.
            layer = getattr(self.model.backbone, name)
            registries = ('_forward_hooks', '_forward_pre_hooks',
                          '_backward_hooks', '_backward_pre_hooks')
            before = {k: set(getattr(layer, k, {})) for k in registries}
            inferer = SaliencyInferer(
                cam_name=self.method,
                target_layers=f'backbone.{name}',
                class_idx=target,
                postprocessing=lambda cam: cam,
            )
            try:
                self.model.zero_grad(set_to_none=True)
                with torch.enable_grad():
                    cam = inferer(x.detach().requires_grad_(True), self.model)
                if cam.ndim != 5 or cam.shape[:2] != (1, 1):
                    raise RuntimeError(f'Unexpected CAM shape: {cam.shape}')
                if cam.shape[-3:] != x.shape[-3:]:
                    cam = F.interpolate(cam, size=x.shape[-3:], mode='trilinear', align_corners=False)
                maps[name] = normalize_map(cam[0, 0].detach().float().cpu().numpy())
            finally:
                for k in registries:
                    registry = getattr(layer, k, {})
                    for hook_id in set(registry) - before[k]:
                        registry.pop(hook_id, None)
                self.model.zero_grad(set_to_none=True)
        return maps, pred, target, probs

    def close(self):
        pass


def normalize_map(array):
    array = np.asarray(array, dtype=np.float32)
    lo, hi = float(array.min()), float(array.max())
    return (array - lo) / (hi - lo) if hi > lo else np.zeros_like(array)


def integrated_gradients(model, x, target, steps=16):
    """Full-network Integrated Gradients with a zero baseline.

    Uses a trapezoidal Riemann approximation; runs one 3D volume per
    forward/backward pass to avoid large GPU batches. Returns signed
    attributions [2,D,H,W]. Zero baseline is a methodological choice.
    """
    if steps < 2:
        raise ValueError('Integrated Gradients requires at least 2 steps')
    baseline = torch.zeros_like(x)
    delta = x - baseline
    total_grad = torch.zeros_like(x)
    for i in range(steps + 1):
        alpha = i / steps
        scaled = (baseline + alpha * delta).detach().requires_grad_(True)
        with torch.enable_grad():
            score = model(scaled)[0, target]
            grad = torch.autograd.grad(score, scaled)[0]
        weight = 0.5 if i in (0, steps) else 1.0
        total_grad += weight * grad.detach()
        del scaled, grad, score
    result = delta * total_grad / steps
    return result[0].detach().float().cpu().numpy()


def save_nifti_voxel_space(array, path):
    # Cropping in the original pipeline does not update spatial affine.
    # Identity is deliberately labeled as CROPPED_VOXEL_SPACE, not native MRI.
    nib.save(nib.Nifti1Image(np.asarray(array, dtype=np.float32), np.eye(4)), str(path))


# def display_cam(cam, alpha=0.85):
#     """Volume-wise positive CAM contrast; display only, no brain masking."""
#     cam = np.asarray(cam, dtype=np.float32)
#     positive = cam[np.isfinite(cam) & (cam > 0)]
#     if not positive.size:
#         return np.zeros_like(cam), np.zeros_like(cam)
#     upper = max(float(np.percentile(positive, 99)), 1e-12)
#     heat = np.clip(np.nan_to_num(cam) / upper, 0, 1)
#     opacity = alpha * np.clip((heat - 0.05) / 0.20, 0, 1)
#     return heat, opacity
def display_cam(cam, alpha=0.70):
    cam = np.asarray(cam, dtype=np.float32)
    cam = np.nan_to_num(cam)
    cam = np.maximum(cam, 0)

    positive = cam[cam > 0]

    if positive.size == 0:
        return np.zeros_like(cam), np.zeros_like(cam)

    upper = max(float(np.percentile(positive, 99.9)), 1e-12)

    heat = np.clip(cam / upper, 0, 1)
    opacity = alpha * heat**3

    return heat, opacity
def save_overlay(x, cam, path, alpha=0.85, channel=1):
    flair = x[0,channel].detach().cpu().float().numpy()
    display, opacity = display_cam(cam, alpha)
    fig, axes = plt.subplots(1,3,figsize=(15,5))
    for axis, ax in enumerate(axes):
        idx = flair.shape[axis]//2
        base = np.rot90(np.take(flair,idx,axis=axis))
        heat = np.rot90(np.take(display,idx,axis=axis))
        a = np.rot90(np.take(opacity,idx,axis=axis))
        ax.imshow(base, cmap='gray')
        ax.imshow(heat, cmap='turbo', vmin=0, vmax=1, alpha=a)
        ax.set_title(f'Voxel axis {axis} | slice {idx}')
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(path,dpi=300,bbox_inches='tight')
    plt.close(fig)



def save_axial_galleries(x, combined_cam, ig_signed, output_dir,
                         axial_axis=2, step=4, alpha=0.85):
    """Matched axial galleries: T1w/FLAIR anatomy, CAM, and signed IG per modality.

    Signed IG: red = positive contribution to the chosen class logit relative
    to the zero baseline; blue = negative. Thresholding is display-only.
    Slice selection depends on FLAIR brain occupancy, not attribution strength.
    The chosen voxel axis must be verified against anatomical orientation.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    images = {
        'T1w': x[0, 0].detach().float().cpu().numpy(),
        'FLAIR': x[0, 1].detach().float().cpu().numpy(),
    }
    flair = images['FLAIR']
    if axial_axis not in (0, 1, 2) or step < 1:
        raise ValueError('axial_axis must be 0, 1, 2; step must be >= 1')
    if combined_cam.shape != flair.shape:
        raise ValueError('Combined CAM shape does not match FLAIR')
    if ig_signed is not None and tuple(ig_signed.shape) != (2, *flair.shape):
        raise ValueError(f'Expected signed IG [2,{flair.shape}], got {ig_signed.shape}')

    occupancy = np.asarray([
        np.count_nonzero(np.take(flair, i, axis=axial_axis) > 0)
        for i in range(flair.shape[axial_axis])
    ])
    if occupancy.max() == 0:
        raise ValueError('FLAIR has no foreground')
    eligible = np.flatnonzero(occupancy >= 0.25 * occupancy.max())
    indices = np.arange(int(eligible[0]), int(eligible[-1]) + 1, step)
    if indices[-1] != eligible[-1]:
        indices = np.append(indices, int(eligible[-1]))

    # One shared signed-IG scale across both modalities for this subject.
    # Keep raw signed NIfTI arrays unchanged for quantitative comparisons.
    signed_scale = None
    if ig_signed is not None:
        mask = (images['T1w'] > 0) | (flair > 0)
        vals = np.abs(ig_signed[:, mask])
        vals = vals[np.isfinite(vals)]
        signed_scale = max(float(np.percentile(vals, 99.5)), 1e-12) if vals.size else 1e-12

    panels = [('FLAIR_original', 'FLAIR', None, 'none'),
              ('T1w_original', 'T1w', None, 'none'),
              ('combined_GradCAM_FLAIR', 'FLAIR', combined_cam, 'positive')]
    if ig_signed is not None:
        panels.extend([
            ('FLAIR_IG_signed', 'FLAIR', ig_signed[1], 'signed'),
            ('T1w_IG_signed', 'T1w', ig_signed[0], 'signed'),
        ])

    for name, modality, heatmap, kind in panels:
        background = images[modality]
        foreground = background[background > 0]
        vmax = max(float(np.percentile(foreground, 99.5)), 1e-6) if foreground.size else 1.0
        subdir = output_dir / name
        subdir.mkdir(exist_ok=True)
        cols = 5
        rows = int(np.ceil(len(indices) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(15, 3.1 * rows), squeeze=False)
        axes = axes.ravel()

        if kind == 'positive':
            display, opacity = display_cam(heatmap, alpha)

        def draw(ax, idx, title=False):
            base = np.rot90(np.take(background, int(idx), axis=axial_axis))
            ax.imshow(base, cmap='gray', vmin=0, vmax=vmax)
            if kind == 'positive':
                h = np.rot90(np.take(display, int(idx), axis=axial_axis))
                a = np.rot90(np.take(opacity, int(idx), axis=axial_axis))
                ax.imshow(h, cmap='turbo', vmin=0, vmax=1, alpha=a)
            elif kind == 'signed':
                h = np.rot90(np.take(heatmap, int(idx), axis=axial_axis))
                # Transparent below 10% of shared robust attribution scale.
                visibility = np.clip((np.abs(h) / signed_scale - 0.10) / 0.40, 0, 1)
                visibility *= (base > 0)
                ax.imshow(h, cmap='RdBu_r', vmin=-signed_scale, vmax=signed_scale,
                          alpha=alpha * visibility)
            if title:
                ax.set_title(f'Slice {int(idx)}', fontsize=10)
            ax.axis('off')

        for ax, idx in zip(axes, indices):
            draw(ax, idx, title=True)
            one_fig, one_ax = plt.subplots(figsize=(5, 5))
            draw(one_ax, idx)
            one_fig.savefig(subdir / f'slice_{int(idx):03d}.png', dpi=300,
                            bbox_inches='tight', pad_inches=0)
            plt.close(one_fig)
        for ax in axes[len(indices):]:
            ax.axis('off')
        fig.suptitle(name.replace('_', ' ') + f' | voxel axis {axial_axis}', fontsize=14)
        if kind == 'signed':
            import matplotlib.colors as mcolors
            import matplotlib.cm as cm
            scalar = cm.ScalarMappable(norm=mcolors.Normalize(-signed_scale, signed_scale),
                                       cmap='RdBu_r')
            fig.colorbar(scalar, ax=list(axes), orientation='horizontal',
                         fraction=0.015, pad=0.025,
                         label='Signed IG: blue negative | red positive (class logit)')
        else:
            fig.tight_layout()
        fig.savefig(output_dir / f'{name}_gallery.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

    (output_dir / 'slice_indices.json').write_text(json.dumps({
        'voxel_axis': int(axial_axis), 'step': int(step),
        'indices': [int(i) for i in indices],
        'ig_shared_scale_within_subject': signed_scale,
        'ig_baseline': 'zero',
        'cam_display': 'turbo; positive voxel p99.9 scaling per volume; cubic opacity; no brain masking',
        'note': 'Verify axial direction; identity affine does not encode native anatomy. '
                'Red/blue indicates sign of attribution to target class logit.'
    }, indent=2))
    return indices


def load_checkpoint(model, checkpoint_path, device):
    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint)) if isinstance(checkpoint,dict) else checkpoint
    state = {k.removeprefix('module.'):v for k,v in state.items()}
    expected_shape = tuple(model.fc1.weight.shape)
    saved_fc1 = state.get('fc1.weight')
    if saved_fc1 is not None and tuple(saved_fc1.shape) != expected_shape:
        raise ValueError(
            f'Incompatible Fazekas classifier checkpoint: fc1.weight has '
            f'shape {tuple(saved_fc1.shape)}, but this five-encoder model '
            f'expects {expected_shape}. Train the five-encoder classifier '
            'and test its new best_model.pth; do not use the four-encoder '
            'classifier checkpoint or the brain-age pretraining checkpoint '
            'directly for evaluation.'
        )
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def test(test_loader, model, output_dir, target_mode='predicted', ig_steps=16,
         combined_weights=None, skip_ig=False, axial_axis=2, axial_step=4, cam_method='GradCAM'):
    """Evaluate test set, export five per-layer CAMs, heuristic mean, and signed IG."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    records = []
    if combined_weights is None:
        combined_weights = np.ones(len(LAYERS), dtype=float) / len(LAYERS)
    else:
        combined_weights = np.asarray(combined_weights, dtype=float)
        if len(combined_weights) != len(LAYERS) or np.any(combined_weights < 0) or combined_weights.sum() <= 0:
            raise ValueError('Provide five nonnegative weights with positive sum')
        combined_weights /= combined_weights.sum()
    cam_engine = MultiLayerGradCAM3D(model, cam_method)
    try:
        for index, batch in enumerate(test_loader):
            x = batch['img'].to(device)
            if x.shape[0] != 1 or x.shape[1] != 2:
                raise ValueError(f'Expected [1,2,D,H,W], got {tuple(x.shape)}')
            true = int(batch['label'].reshape(-1)[0].item())
            raw_id = batch['subject_id']
            subject_id = str(raw_id[0] if isinstance(raw_id,(list,tuple)) else raw_id)
            subject_id = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in subject_id)

            # Export the exact two-channel input after all MONAI test transforms.
            # Voxel-space affine matches the existing CAM/IG exports; it is not
            # the original scanner affine after padding/cropping.
            cropped_dir = output_dir / 'cropped_inputs'
            cropped_dir.mkdir(parents=True, exist_ok=True)
            for channel, modality in enumerate(('T1w', 'FLAIR')):
                cropped_path = cropped_dir / f'{index:03d}_{subject_id}_{modality}_cropped192_CROPPED_VOXEL_SPACE.nii.gz'
                if not cropped_path.exists():
                    cropped_array = x[0, channel].detach().cpu().numpy()
                    save_nifti_voxel_space(cropped_array, cropped_path)
                    print(f'[Saved cropped input] {cropped_path}', flush=True)
            target = true if target_mode == 'true' else None
            maps, pred, cam_target, probs = cam_engine(x, target)
            stem = f'{index:03d}_{subject_id}_class{cam_target}'
            for name, cam in maps.items():
                save_nifti_voxel_space(cam, output_dir / f'{stem}_{name}_CAM_CROPPED_VOXEL_SPACE.nii.gz')
                save_overlay(x, cam, output_dir / f'{stem}_{name}_FLAIR_overlay.png')
            # Equal-weight mean of per-layer *normalized* CAMs is illustrative,
            # not a faithful attribution of the entire classifier.
            combined = sum(float(w) * maps[name] for w, name in zip(combined_weights, LAYERS))
            combined = normalize_map(combined)
            save_nifti_voxel_space(combined, output_dir / f'{stem}_HEURISTIC_combined_CAM_CROPPED_VOXEL_SPACE.nii.gz')
            save_overlay(x, combined, output_dir / f'{stem}_HEURISTIC_combined_FLAIR_overlay.png')
            ig_signed = None
            if not skip_ig:
                # Disable CAM hooks during repeated IG forward/backward passes.
                cam_engine.close()
                try:
                    ig = integrated_gradients(model, x, cam_target, steps=ig_steps)
                finally:
                    cam_engine = MultiLayerGradCAM3D(model, cam_method)
                ig_signed = ig
                for channel, modality in enumerate(('T1w', 'FLAIR')):
                    signed = ig[channel]
                    magnitude = normalize_map(np.abs(signed))
                    save_nifti_voxel_space(signed, output_dir / f'{stem}_{modality}_IG_SIGNED_CROPPED_VOXEL_SPACE.nii.gz')
                    save_overlay(x, magnitude, output_dir / f'{stem}_{modality}_IG_magnitude_overlay.png',
                                 channel=channel)
            save_axial_galleries(
                x, combined, ig_signed,
                output_dir / 'axial_galleries' / f'{index:03d}_{subject_id}',
                axial_axis=axial_axis, step=axial_step
            )
            records.append({'subject_id':subject_id,'true':true,'pred':pred,
                            'attribution_target':cam_target,'p0':float(probs[0]),
                            'p1':float(probs[1]),'p2':float(probs[2])})
            print(f'[{index+1}/{len(test_loader)}] {subject_id}: true={true}, pred={pred}, p={np.round(probs,3)}',flush=True)
    finally:
        cam_engine.close()
    pd.DataFrame(records).to_csv(output_dir / 'test_predictions.csv',index=False)
    if not records:
        raise RuntimeError('Test loader produced no samples')
    y_true=[r['true'] for r in records]
    y_pred=[r['pred'] for r in records]
    metrics={'n':len(records),'accuracy':accuracy_score(y_true,y_pred),
             'balanced_accuracy':balanced_accuracy_score(y_true,y_pred),
             'macro_f1':f1_score(y_true,y_pred,labels=[0,1,2],average='macro',zero_division=0),
             'qwk':cohen_kappa_score(y_true,y_pred,labels=[0,1,2],weights='quadratic'),
             'mae':mean_absolute_error(y_true,y_pred),
             'confusion_matrix':confusion_matrix(y_true,y_pred,labels=[0,1,2]).tolist()}
    (output_dir / 'test_metrics.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))
    return metrics


def resolve_path(value, config_path):
    """Resolve relative YAML paths relative to the config file's directory."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else (Path(config_path).resolve().parent / path).resolve()


def main():
    parser = argparse.ArgumentParser(description='Standalone Fazekas test + multi-layer 3D Grad-CAM + IG')
    parser.add_argument('--config', required=True, help='Training YAML with optional explainability section')
    parser.add_argument('--checkpoint', default=None, help='Override explainability.checkpoint')
    parser.add_argument('--output', default=None, help='Override explainability.output_dir')
    parser.add_argument('--ig-steps', type=int, default=None, help='Override explainability.ig_steps')
    parser.add_argument('--skip-ig', action='store_true', help='Disable Integrated Gradients')
    parser.add_argument('--cam-weights', type=float, nargs=5, default=None)
    parser.add_argument('--target', choices=['predicted', 'true'], default=None)
    parser.add_argument('--cache-rate', type=float, default=None)
    parser.add_argument('--axial-axis', type=int, choices=[0,1,2], default=None,
                        help='Voxel axis corresponding to axial slices; verify orientation')
    parser.add_argument('--axial-step', type=int, default=None,
                        help='Sample every N slices through the brain foreground')
    parser.add_argument('--cam-method', choices=['GradCAM', 'GradCAMpp'], default=None)
    parser.add_argument('--cam-methods', nargs='+', choices=['GradCAM', 'GradCAMpp'], default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    exp = cfg.get('explainability') or {}
    if args.cam_method and args.cam_methods:
        parser.error('Use either --cam-method or --cam-methods, not both.')
    methods = args.cam_methods or ([args.cam_method] if args.cam_method else None)
    if methods is None:
        methods = exp.get('cam_methods', [exp.get('cam_method', 'GradCAM')])
    if not isinstance(methods, list) or not methods or any(m not in ('GradCAM', 'GradCAMpp') for m in methods):
        raise ValueError('cam_methods must be a nonempty list containing GradCAM and/or GradCAMpp')
    methods = list(dict.fromkeys(methods))
    # Resolve the experiment directory from the configured root first.
    # Never silently ignore run.root_dir or depend on the script location.
    run_name = Path(cfg['run']['directory_name']).expanduser()
    root_setting = cfg['run'].get('root_dir')
    if run_name.is_absolute():
        run_dir = run_name.resolve()
    elif root_setting:
        run_dir = (resolve_path(root_setting, args.config) / run_name).resolve()
    else:
        # Convenience for runs launched from either the experiment directory
        # or its parent, while retaining YAML-relative compatibility.
        cwd = Path.cwd().resolve()
        config_parent = Path(args.config).resolve().parent
        candidates = [
            cwd if cwd.name == run_name.name else cwd / run_name,
            cwd.parent / run_name,
            config_parent / run_name,
        ]
        run_dir = next((p for p in candidates if (p / 'best_model.pth').is_file()), candidates[0])
    print(f'[Paths] cwd={Path.cwd()}')
    print(f'[Paths] config={Path(args.config).resolve()}')
    print(f'[Paths] experiment={run_dir}')
    data_root = resolve_path(cfg['data']['data_root'], args.config)
    csv_path = data_root / cfg['data']['matched_csv_name']
    if not csv_path.is_file():
        raise FileNotFoundError(f'Dataset CSV not found: {csv_path}')

    # IMPORTANT: warm_start.ckpt is a pretraining checkpoint, not the trained
    # Fazekas classification model. It must never be used for this test.
    ckpt_setting = args.checkpoint or exp.get('checkpoint')
    if ckpt_setting:
        checkpoint = resolve_path(ckpt_setting, args.config)
    else:
        checkpoint = run_dir / 'best_model.pth'  # dynamic: <run.directory_name>/best_model.pth
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f'Fine-tuned Fazekas checkpoint not found: {checkpoint}\n'
            'Check run.root_dir + run.directory_name, or pass --checkpoint. '
            'warm_start.ckpt is not the fine-tuned classifier.')

    output_setting = args.output or exp.get('output_dir')
    output = resolve_path(output_setting, args.config) if output_setting else run_dir / 'saliency_inferer_five_encoder_test'  # dynamic
    output.mkdir(parents=True, exist_ok=True)
    # load_data saves split CSVs under directory_name. Write these to the
    # explainability output folder, NOT the training run directory.
    split_dir = output / 'split_metadata'
    split_dir.mkdir(parents=True, exist_ok=True)

    cache_rate = args.cache_rate if args.cache_rate is not None else float(exp.get('cache_rate', 0.0))
    ig_steps = args.ig_steps if args.ig_steps is not None else int(exp.get('ig_steps', 16))
    axial_axis = args.axial_axis if args.axial_axis is not None else int(exp.get('axial_axis', 2))
    axial_step = args.axial_step if args.axial_step is not None else int(exp.get('axial_step', 4))
    if axial_axis not in (0, 1, 2) or axial_step < 1:
        raise ValueError('explainability.axial_axis must be 0, 1, or 2 and axial_step >= 1')
    target = args.target or exp.get('target', 'predicted')
    if target not in ('predicted', 'true'):
        raise ValueError('explainability.target must be predicted or true')
    skip_ig = args.skip_ig or not bool(exp.get('integrated_gradients', True))
    cam_weights = args.cam_weights if args.cam_weights is not None else exp.get('cam_weights')
    if cam_weights is not None and len(cam_weights) != len(LAYERS):
        raise ValueError(
            f'Expected {len(LAYERS)} CAM weights for {LAYERS}, got '
            f'{len(cam_weights)}. Update explainability.cam_weights in YAML '
            'to [1, 1, 1, 1, 1], or override with --cam-weights 1 1 1 1 1.'
        )
    if not skip_ig and ig_steps < 2:
        raise ValueError('Integrated Gradients needs ig_steps >= 2')
    if int(cfg['model'].get('in_channels', 2)) != 2:
        raise ValueError('This visualization script expects T1w + FLAIR (model.in_channels: 2).')
    if int(cfg['run'].get('num_classes', 3)) != 3:
        raise ValueError('This evaluation script expects three Fazekas classes.')

    _, test_loader = load_data(
        directory_name=str(split_dir), full_data_path=str(csv_path),
        val_samples_class0=int(cfg['data'].get('val_samples_class0', 10)),
        val_samples_class1=int(cfg['data'].get('val_samples_class1', 10)),
        val_samples_class2=int(cfg['data'].get('val_samples_class2', 10)),
        test_samples_class0=int(cfg['data'].get('test_samples_class0', 10)),
        test_samples_class1=int(cfg['data'].get('test_samples_class1', 10)),
        test_samples_class2=int(cfg['data'].get('test_samples_class2', 5)),
        train_samples_total=cfg['data'].get('train_samples_total'),
        cache_rate=cache_rate, num_workers=int(cfg['data'].get('num_workers', 0)),
        batch_size=1, seed=int(cfg['run'].get('seed', 42)))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Gradient-based explainability must NOT use activation checkpointing.
    backbone = SwinUNETR(in_channels=2, out_channels=3, use_checkpoint=False)
    model = SwinUNETRClassifier(
        backbone=backbone, num_classes=3,
        hidden_dim=int(cfg['model'].get('hidden_dim', 64)),
        dropout=float(cfg['model'].get('dropout', 0.6)))
    model = load_checkpoint(model, checkpoint, device)
    print(f'Device: {device} | fine-tuned checkpoint: {checkpoint} | output: {output}', flush=True)
    print(f'IG: {not skip_ig}, steps: {ig_steps}, CAM target: {target}', flush=True)
    for index, method in enumerate(methods):
        method_output = output / method
        print(f'[CAM {index+1}/{len(methods)}] {method} -> {method_output}', flush=True)
        test(test_loader, model, method_output, target_mode=target, ig_steps=ig_steps,
             combined_weights=cam_weights, skip_ig=skip_ig or index > 0,
             axial_axis=axial_axis, axial_step=axial_step, cam_method=method)



if __name__ == '__main__':
    main()
