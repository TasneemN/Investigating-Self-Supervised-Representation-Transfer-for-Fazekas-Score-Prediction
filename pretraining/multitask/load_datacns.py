import numpy as np
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from monai.data import CacheDataset, ThreadDataLoader
from monai.data import Dataset, DataLoader, pad_list_data_collate
from transforms import *
from loss import *
from transforms import (
    train_transforms,
    val_transforms,
    test_transforms,
)



def load_multitask_dataloaders_groupwise(
    Full_Data=None,
    output_dir="swinunetr_multitask_joint",
    batch_size_train=2,
    batch_size_val=2,
    batch_size_test=1,
    num_workers=0,
):
    # ---------- Load CSV ----------
    full_data = pd.read_csv(Full_Data)
    print("Columns in CSV:", full_data.columns.tolist())
    print(full_data.head())

    # Basic columns expected:
    # imgs, flair, noisyage, nonnoisyage, mask, SubjectID, Age, Sex

    # Internal helper columns
    full_data["Prefix"] = full_data["SubjectID"]
    full_data["chronological_age"] = full_data["Age"]
    full_data["SexGroup"] = full_data["Sex"].map({"M": "Male", "F": "Female"})

    # ---------- Age bins: 20–80 in 5-year intervals ----------
    bins = [20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80]
    labels = [
        "20-25", "25-30", "30-35", "35-40", "40-45",
        "45-50", "50-55", "55-60", "60-65", "65-70",
        "70-75", "75-80"
    ]

    full_data["AgeGroup"] = pd.cut(
        full_data["chronological_age"],
        bins=bins,
        labels=labels,
        right=False,
    )

    # Filter out subjects outside [20,80)
    before = len(full_data)
    full_data = full_data[~full_data["AgeGroup"].isnull()].copy()
    after = len(full_data)
    print(f"Filtered out {before - after} subjects outside 20–80 years.")
    print("Rows in full_data after filtering:", len(full_data))

    # Stratify group: Sex + AgeGroup
    full_data["StratifyGroup"] = full_data["Sex"] + "_" + full_data["AgeGroup"].astype(str)

    # ---------- Define GroupID so A/B stay together ----------
    # Example: NORM101A, NORM101B -> GroupID = "NORM101"
    full_data["GroupID"] = full_data["SubjectID"].str[:-1]


    # ---------- Group-level DF for splitting ----------
    group_df = (
        full_data
        .groupby("GroupID")["StratifyGroup"]
        .agg(lambda x: x.mode().iat[0] if not x.mode().empty else x.iloc[0])
        .reset_index()
    )

    # ---------- Group-level Train / Val / Test split (70 / 20 / 10) ----------
    try:
        # 10% of groups -> test
        group_train_val, group_test = train_test_split(
            group_df,
            test_size=0.10,
            stratify=group_df["StratifyGroup"],
            random_state=42,
        )

        # Remaining 90% of groups -> train (70%) + val (20% total)
        val_fraction_of_remaining = 0.20 / 0.90  # ~0.2222
        group_train, group_val = train_test_split(
            group_train_val,
            test_size=val_fraction_of_remaining,
            stratify=group_train_val["StratifyGroup"],
            random_state=42,
        )

        # Map group splits back to full_data
        train_data = full_data[full_data["GroupID"].isin(group_train["GroupID"])].copy()
        val_data   = full_data[full_data["GroupID"].isin(group_val["GroupID"])].copy()
        test_data  = full_data[full_data["GroupID"].isin(group_test["GroupID"])].copy()

    except Exception as e:
        print(f"Error during group-wise train_test_split: {e}")
        print("StratifyGroup counts (group level):")
        print(group_df["StratifyGroup"].value_counts())
        raise

    print(f"Train rows: {len(train_data)}, Val rows: {len(val_data)}, Test rows: {len(test_data)}")
    print("Sum of splits:", len(train_data) + len(val_data) + len(test_data))
    print("Rows in full_data after filtering:", len(full_data))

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


    # -------------------------------------------------
    # 4. Create data records for MONAI Datasets
    # -------------------------------------------------
    # ---------- Build multitask record dicts ----------
    def make_multitask_records(df, split):
        if split == "train":
            return [
                {
                    "t1w": row["imgs"],          # T1w path
                    "t2f": row["flair"],         # T2F/FLAIR path
                    "age": row["noisyage"],      # voxel-wise age map (train)
                    "mask": row["mask"],
                }
                for _, row in df.iterrows()
            ]
        else:
            return [
                {
                    "t1w": row["imgs"],
                    "t2f": row["flair"],
                    "nonnoisyage": row["nonnoisyage"],  # voxel-wise age map (val/test)
                    "mask": row["mask"],
                }
                for _, row in df.iterrows()
            ]

    train_list = make_multitask_records(train_data, "train")
    val_list   = make_multitask_records(val_data,   "val")
    test_list  = make_multitask_records(test_data,  "test")


    # -------------------------------------------------
    # 5. Wrap with CacheDataset + ThreadDataLoader
    # -------------------------------------------------
    # ---------- MONAI datasets ----------
    ds_train = CacheDataset(train_list, train_transforms, cache_rate=1.0,   num_workers=num_workers)
    ds_val   = CacheDataset(val_list,   val_transforms,   cache_rate=1.0,   num_workers=num_workers)
    ds_test  = CacheDataset(test_list,  test_transforms,  cache_rate=1.0, num_workers=num_workers)

    train_loader = ThreadDataLoader(ds_train, batch_size=batch_size_train, shuffle=True,  num_workers=num_workers, drop_last=True)
    val_loader   = ThreadDataLoader(ds_val,   batch_size=batch_size_val,   shuffle=False, num_workers=num_workers, drop_last=False)
    test_loader  = ThreadDataLoader(ds_test,  batch_size=batch_size_test,  shuffle=False, num_workers=num_workers, drop_last=False)

    return {
        "multitask": {
            "ds_train": ds_train,
            "train_loader": train_loader,
            "ds_val": ds_val,
            "val_loader": val_loader,
            "ds_test": ds_test,
            "test_loader": test_loader,
        },
        "splits": {
            "train_csv": train_csv_path,
            "val_csv": val_csv_path,
            "test_csv": test_csv_path,
            "output_dir": output_dir,
        },
    }
