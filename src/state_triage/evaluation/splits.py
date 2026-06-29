from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from state_triage.domain.enums import SplitType


@dataclass(slots=True)
class SplitSpec:
    split_type: SplitType
    split_name: str
    seed: int
    train_ids: np.ndarray
    test_ids: np.ndarray



def generate_splits(df: pd.DataFrame, seeds: list[int], random_test_size: float = 0.2) -> list[SplitSpec]:
    splits: list[SplitSpec] = []

    idx = df.index.to_numpy()
    y = df["flaky_label"].astype(int).to_numpy()

    for seed in seeds:
        train_idx, test_idx = train_test_split(
            idx,
            test_size=random_test_size,
            random_state=seed,
            stratify=y,
        )
        splits.append(
            SplitSpec(
                split_type=SplitType.RANDOM,
                split_name=f"random_seed_{seed}",
                seed=seed,
                train_ids=train_idx,
                test_ids=test_idx,
            )
        )

    workloads = sorted(df["workload_type"].dropna().unique().tolist())
    for seed in seeds:
        _ = seed
        for workload in workloads:
            test_idx = df.index[df["workload_type"] == workload].to_numpy()
            train_idx = df.index[df["workload_type"] != workload].to_numpy()
            splits.append(
                SplitSpec(
                    split_type=SplitType.CROSS_WORKLOAD,
                    split_name=f"cross_workload_{workload}",
                    seed=seed,
                    train_ids=train_idx,
                    test_ids=test_idx,
                )
            )

    versions = sorted(df["db_version"].dropna().unique().tolist())
    if len(versions) > 1:
        for seed in seeds:
            _ = seed
            for version in versions[-2:]:
                test_idx = df.index[df["db_version"] == version].to_numpy()
                train_idx = df.index[df["db_version"] != version].to_numpy()
                splits.append(
                    SplitSpec(
                        split_type=SplitType.CROSS_VERSION,
                        split_name=f"cross_version_{version}",
                        seed=seed,
                        train_ids=train_idx,
                        test_ids=test_idx,
                    )
                )

    return splits
