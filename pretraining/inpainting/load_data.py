import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from monai.data import CacheDataset, ThreadDataLoader

from transforms import *
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from monai.data import CacheDataset, ThreadDataLoader

from transforms import train_transforms, val_transforms, test_transforms
# train/val/test_transforms are expected to use keys ["t1", "flair", "mask"]


def load_data(
    output_dir: str,
    csv_path: str,
):
    """
    Load and split the dataset into training (70%), validation (20%), and test (10%)
    with:
      - stratification by Sex + AgeGroup
      - grouping so that NORM145A and NORM145B (same base ID) are always in
        the same split.

    CSV must contain columns:
        imgs, flair, noisyage, nonnoisyage, mask, SubjectID, Age, Sex

    For the inpainting task:
      - imgs  -> T1 path
      - flair -> FLAIR path
      - mask  -> binary brain mask (not the inpainting hole mask)
      - masked inputs are generated on the fly in the transforms.
    """
    # ---------- Load CSV ----------
    full_data = pd.read_csv(csv_path)
    print("Columns in CSV:", full_data.columns.tolist())
    print(full_data.head())

    # Basic columns expected:
    # imgs, flair, noisyage, nonnoisyage, mask, SubjectID, Age, Sex

        # Internal helper columns
    # ============================================================
    # IDENTIFY DATASET AND SUBJECT GROUPS
    # ============================================================

    full_data["SubjectID"] = (
        full_data["SubjectID"].astype(str).str.strip()
    )

    full_data["chronological_age"] = pd.to_numeric(
        full_data["Age"], errors="coerce"
    )

    full_data["Sex"] = (
        full_data["Sex"].astype(str).str.strip().str.upper()
    )

    # Keep original helper columns
    full_data["Prefix"] = full_data["SubjectID"]
    full_data["SexGroup"] = full_data["Sex"].map({
        "M": "Male",
        "F": "Female"
    })

    # Identify dataset without regex
    is_cns = (
        full_data["SubjectID"]
        .str.upper()
        .str.startswith("NORM")
    )

    is_neuro = full_data["SubjectID"].str.isdigit()

    if not (is_cns | is_neuro).all():
        invalid = full_data.loc[
            ~(is_cns | is_neuro), "SubjectID"
        ].unique()

        raise ValueError(f"Unrecognized SubjectIDs: {invalid[:20]}")

    full_data["Dataset"] = np.where(
        is_cns, "CNS", "Neurocognitive"
    )

    # ============================================================
    # DEFINE SUBJECT GROUPS
    # ============================================================

    full_data["GroupID"] = ""

    # CNS: NORM101A / NORM101B -> CNS_NORM101
    full_data.loc[is_cns, "GroupID"] = (
        "CNS_"
        + full_data.loc[is_cns, "SubjectID"]
        .str.upper()
        .str.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    )

    # Neurocognitive: 101 -> Neurocognitive_101
    full_data.loc[is_neuro, "GroupID"] = (
        "Neurocognitive_"
        + full_data.loc[is_neuro, "SubjectID"]
    )

    # ============================================================
    # AGE FILTERING: 20 <= Age < 80
    # ============================================================

    bins = list(range(20, 85, 5))

    before = len(full_data)

    full_data["AgeGroup"] = pd.cut(
        full_data["chronological_age"],
        bins=bins,
        right=False
    )

    full_data = full_data.dropna(
        subset=["AgeGroup"]
    ).copy()

    if not full_data["Sex"].isin(["M", "F"]).all():
        raise ValueError("Unexpected Sex values in CSV.")

    print(f"Filtered out {before - len(full_data)} rows.")
    print(f"Remaining rows: {len(full_data)}")

    # ============================================================
    # GROUP-LEVEL STRATIFICATION
    # ============================================================

    full_data["AgeGroup10"] = pd.cut(
        full_data["chronological_age"],
        bins=list(range(20, 90, 10)),
        right=False
    )

    full_data["StratifyGroup"] = (
        full_data["Dataset"]
        + "_"
        + full_data["Sex"]
        + "_"
        + full_data["AgeGroup10"].astype(str)
    )

    group_df = (
        full_data.groupby("GroupID", as_index=False)
        .agg(
            Dataset=("Dataset", "first"),
            Sex=("Sex", "first"),
            StratifyGroup=(
                "StratifyGroup",
                lambda x: x.mode().iat[0]
            )
        )
    )

    # Fall back to dataset + sex if age strata are too small
    counts = group_df["StratifyGroup"].value_counts()

    if counts.min() < 10:
        print(
            "Some age/sex/dataset strata are too small. "
            "Using dataset + sex stratification."
        )

        group_df["StratifyGroup"] = (
            group_df["Dataset"]
            + "_"
            + group_df["Sex"]
        )
    if counts.min() < 2:
        raise ValueError(
            "Some stratification groups contain fewer than 2 subjects."
        )

    print("\nGroup-level stratification:")
    print(group_df["StratifyGroup"].value_counts())

    # ============================================================
    # TRAIN / VALIDATION / TEST SPLIT (70 / 20 / 10)
    # ============================================================

    try:
        group_train_val, group_test = train_test_split(
            group_df,
            test_size=0.10,
            stratify=group_df["StratifyGroup"],
            random_state=42
        )

        group_train, group_val = train_test_split(
            group_train_val,
            test_size=0.20 / 0.90,
            stratify=group_train_val["StratifyGroup"],
            random_state=42
        )

        train_data = full_data[
            full_data["GroupID"].isin(group_train["GroupID"])
        ].copy()

        val_data = full_data[
            full_data["GroupID"].isin(group_val["GroupID"])
        ].copy()

        test_data = full_data[
            full_data["GroupID"].isin(group_test["GroupID"])
        ].copy()

    except Exception as e:
        print(f"Error during group-wise train_test_split: {e}")
        print(group_df["StratifyGroup"].value_counts())
        raise

    # ============================================================
    # VERIFY NO SUBJECT OVERLAP
    # ============================================================

    train_ids = set(train_data["GroupID"])
    val_ids = set(val_data["GroupID"])
    test_ids = set(test_data["GroupID"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    print("\nNo subject overlap between splits.")

    for name, df in [
        ("Train", train_data),
        ("Validation", val_data),
        ("Test", test_data)
    ]:
        print(f"\n{name}:")
        print(f"  Scans: {len(df)}")
        print(f"  Subjects: {df['GroupID'].nunique()}")
        print(df["Dataset"].value_counts())

    # Optional overlap checks
    train_ids = set(train_data["GroupID"])
    val_ids   = set(val_data["GroupID"])
    test_ids  = set(test_data["GroupID"])
    print("GroupIDs overlap train/val:", train_ids & val_ids)
    print("GroupIDs overlap train/test:", train_ids & test_ids)
    print("GroupIDs overlap val/test:", val_ids & test_ids)

    # ---------------------------
    # SAVE TRAIN / VAL / TEST CSVs
    # ---------------------------
    os.makedirs(output_dir, exist_ok=True)
    train_csv_path = os.path.join(output_dir, "train_set.csv")
    val_csv_path   = os.path.join(output_dir, "val_set.csv")
    test_csv_path  = os.path.join(output_dir, "test_set.csv")


    train_data.to_csv(train_csv_path, index=False)
    val_data.to_csv(val_csv_path, index=False)
    test_data.to_csv(test_csv_path, index=False)

    print(f"Saved train split to: {train_csv_path}")
    print(f"Saved val split   to: {val_csv_path}")
    print(f"Saved test split  to: {test_csv_path}")
    print("Rows in full_data after filtering:", len(full_data))
    print("Sum of splits:",
        len(train_data) + len(val_data) + len(test_data))

    train_ids = set(train_data["GroupID"])
    val_ids   = set(val_data["GroupID"])
    test_ids  = set(test_data["GroupID"])

    print("GroupIDs in both train and val:", train_ids & val_ids)
    print("GroupIDs in both train and test:", train_ids & test_ids)
    print("GroupIDs in both val and test:", val_ids & test_ids)



    # ---------- Helper to pull paths ----------
    def extract_data(df):
        t1_list    = list(df["imgs"])   # T1 paths
        flair_list = list(df["flair"])  # FLAIR paths
        mask_list  = list(df["mask"])   # binary brain mask paths
        return t1_list, flair_list, mask_list

    t1_train, flair_train, mask_train   = extract_data(train_data)
    t1_val,   flair_val,   mask_val     = extract_data(val_data)
    t1_test,  flair_test,  mask_test    = extract_data(test_data)

    # ---------- Build dicts matching transforms (t1, flair, mask) ----------
    filenames_train = [
        {"t1": t1_p, "flair": fl_p, "mask": m_p}
        for t1_p, fl_p, m_p in zip(t1_train, flair_train, mask_train)
    ]
    filenames_val = [
        {"t1": t1_p, "flair": fl_p, "mask": m_p}
        for t1_p, fl_p, m_p in zip(t1_val, flair_val, mask_val)
    ]
    filenames_test = [
        {"t1": t1_p, "flair": fl_p, "mask": m_p}
        for t1_p, fl_p, m_p in zip(t1_test, flair_test, mask_test)
    ]

    # ---------- CacheDatasets ----------
    ds_train = CacheDataset(
        data=filenames_train,
        transform=train_transforms,
        cache_rate=1.0,     # cache everything
        num_workers=0,
    )
    ds_val = CacheDataset(
        data=filenames_val,
        transform=val_transforms,
        cache_rate=1.0,
        num_workers=0,
    )
    ds_test = CacheDataset(
        data=filenames_test,
        transform=test_transforms,
        cache_rate=1.0,
        num_workers=0,
    )

    # ---------- DataLoaders ----------
    train_loader = ThreadDataLoader(ds_train, num_workers=0, batch_size=2, shuffle=True)
    val_loader   = ThreadDataLoader(ds_val,   num_workers=0, batch_size=2, shuffle=False)
    test_loader  = ThreadDataLoader(ds_test,  num_workers=0, batch_size=1, shuffle=False)

    return ds_train, train_loader, ds_val, val_loader, ds_test, test_loader
