"""
Data splitting utilities for cross-validation and train/test splits.
"""

import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import pandas as pd
import numpy as np
from sklearn.model_selection import (
    StratifiedKFold, StratifiedGroupKFold, GroupKFold, 
    train_test_split, StratifiedShuffleSplit
)
from collections import Counter


def create_patient_splits(df: pd.DataFrame,
                         n_folds: int = 5,
                         stratify_col: str = 'target',
                         group_col: str = 'patient_id',
                         seed: int = 2022,
                         min_samples_per_fold: int = 10) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Create patient-level stratified k-fold splits to prevent data leakage.
    
    Args:
        df: DataFrame with patient data
        n_folds: Number of folds for cross-validation
        stratify_col: Column to stratify on (target labels)
        group_col: Column defining groups (patients)
        seed: Random seed for reproducibility
        min_samples_per_fold: Minimum samples per fold
        
    Returns:
        List of (train_df, val_df) tuples for each fold
    """
    logging.info(f"Creating {n_folds}-fold patient-level splits")
    
    # Get unique patients with their labels
    patient_labels = df.groupby(group_col)[stratify_col].max().reset_index()
    
    # Check class balance
    class_counts = patient_labels[stratify_col].value_counts()
    logging.info(f"Patient-level class distribution: {dict(class_counts)}")
    
    # Ensure minimum samples per class per fold
    min_class_count = class_counts.min()
    if min_class_count < n_folds:
        logging.warning(
            f"Minority class has only {min_class_count} patients, "
            f"which is less than {n_folds} folds. Consider reducing n_folds."
        )
    
    # Create stratified splits on patient level
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    splits = []
    patients = patient_labels[group_col].values
    labels = patient_labels[stratify_col].values
    
    for fold, (train_patient_idx, val_patient_idx) in enumerate(skf.split(patients, labels)):
        # Get patient IDs for train and validation
        train_patients = patients[train_patient_idx]
        val_patients = patients[val_patient_idx]
        
        # Create train and validation DataFrames
        train_df = df[df[group_col].isin(train_patients)].reset_index(drop=True)
        val_df = df[df[group_col].isin(val_patients)].reset_index(drop=True)
        
        # Validate split quality
        validate_split_quality(train_df, val_df, stratify_col, group_col, fold + 1)
        
        splits.append((train_df, val_df))
    
    logging.info(f"Created {len(splits)} patient-level folds successfully")
    return splits


def create_lesion_splits(df: pd.DataFrame,
                        n_folds: int = 5,
                        stratify_col: str = 'target',
                        seed: int = 2022) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Create lesion-level stratified k-fold splits (without patient grouping).
    
    Note: This may lead to data leakage if patients have multiple lesions.
    Use create_patient_splits for proper patient-level splits.
    
    Args:
        df: DataFrame with lesion data
        n_folds: Number of folds for cross-validation
        stratify_col: Column to stratify on
        seed: Random seed for reproducibility
        
    Returns:
        List of (train_df, val_df) tuples for each fold
    """
    logging.warning(
        "Creating lesion-level splits. This may cause data leakage if "
        "patients have multiple lesions. Consider using patient-level splits."
    )
    
    # Create stratified splits
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    splits = []
    X = df.index.values
    y = df[stratify_col].values
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)
        
        logging.info(
            f"Fold {fold + 1}: Train={len(train_df)}, Val={len(val_df)}, "
            f"Train pos rate={train_df[stratify_col].mean():.3f}, "
            f"Val pos rate={val_df[stratify_col].mean():.3f}"
        )
        
        splits.append((train_df, val_df))
    
    return splits


def create_temporal_splits(df: pd.DataFrame,
                          date_col: str,
                          test_size: float = 0.2,
                          val_size: float = 0.1) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create temporal train/val/test splits based on date.
    
    Args:
        df: DataFrame with temporal data
        date_col: Column containing dates
        test_size: Proportion of data for test set
        val_size: Proportion of data for validation set
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    logging.info("Creating temporal splits based on date")
    
    # Sort by date
    df_sorted = df.sort_values(date_col).reset_index(drop=True)
    
    n_samples = len(df_sorted)
    n_test = int(n_samples * test_size)
    n_val = int(n_samples * val_size)
    n_train = n_samples - n_test - n_val
    
    # Split temporally
    train_df = df_sorted.iloc[:n_train].reset_index(drop=True)
    val_df = df_sorted.iloc[n_train:n_train + n_val].reset_index(drop=True)
    test_df = df_sorted.iloc[n_train + n_val:].reset_index(drop=True)
    
    logging.info(
        f"Temporal splits: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}"
    )
    
    return train_df, val_df, test_df


def create_balanced_splits(df: pd.DataFrame,
                          target_col: str = 'target',
                          group_col: str = 'patient_id',
                          test_size: float = 0.2,
                          seed: int = 2022) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create balanced train/test splits with patient grouping.
    
    Args:
        df: DataFrame with data
        target_col: Target column for stratification
        group_col: Column defining groups (patients)
        test_size: Proportion of data for test set
        seed: Random seed
        
    Returns:
        Tuple of (train_df, test_df)
    """
    # Get patient-level labels
    patient_labels = df.groupby(group_col)[target_col].max().reset_index()
    
    # Split patients
    train_patients, test_patients = train_test_split(
        patient_labels[group_col],
        test_size=test_size,
        stratify=patient_labels[target_col],
        random_state=seed
    )
    
    # Create DataFrames
    train_df = df[df[group_col].isin(train_patients)].reset_index(drop=True)
    test_df = df[df[group_col].isin(test_patients)].reset_index(drop=True)
    
    logging.info(
        f"Balanced splits: Train={len(train_df)} ({len(train_patients)} patients), "
        f"Test={len(test_df)} ({len(test_patients)} patients)"
    )
    
    return train_df, test_df


def create_group_stratified_splits(df: pd.DataFrame,
                                  n_folds: int = 5,
                                  target_col: str = 'target',
                                  group_col: str = 'patient_id',
                                  stratify_col: Optional[str] = None,
                                  seed: int = 2022) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Create group-stratified splits that respect both groups and stratification.
    
    Args:
        df: DataFrame with data
        n_folds: Number of folds
        target_col: Target column
        group_col: Column defining groups
        stratify_col: Additional column for stratification (e.g., site)
        seed: Random seed
        
    Returns:
        List of (train_df, val_df) tuples
    """
    # Prepare group-level data
    if stratify_col:
        # Multi-level stratification
        group_data = df.groupby(group_col).agg({
            target_col: 'max',
            stratify_col: 'first'
        }).reset_index()
        
        # Create combined stratification variable
        group_data['strat_combined'] = (
            group_data[target_col].astype(str) + '_' + 
            group_data[stratify_col].astype(str)
        )
        
        # Use StratifiedGroupKFold
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits_iter = splitter.split(
            group_data[group_col], 
            group_data['strat_combined'], 
            group_data[group_col]
        )
    else:
        # Simple group stratification
        group_data = df.groupby(group_col)[target_col].max().reset_index()
        
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits_iter = splitter.split(group_data[group_col], group_data[target_col])
    
    splits = []
    groups = group_data[group_col].values
    
    for fold, (train_idx, val_idx) in enumerate(splits_iter):
        train_groups = groups[train_idx]
        val_groups = groups[val_idx]
        
        train_df = df[df[group_col].isin(train_groups)].reset_index(drop=True)
        val_df = df[df[group_col].isin(val_groups)].reset_index(drop=True)
        
        validate_split_quality(train_df, val_df, target_col, group_col, fold + 1)
        splits.append((train_df, val_df))
    
    return splits


def validate_split_quality(train_df: pd.DataFrame,
                          val_df: pd.DataFrame,
                          target_col: str,
                          group_col: str,
                          fold: int) -> Dict[str, Any]:
    """
    Validate the quality of train/validation splits.
    
    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        target_col: Target column name
        group_col: Group column name (e.g., patient_id)
        fold: Fold number for logging
        
    Returns:
        Dictionary with validation metrics
    """
    # Check for data leakage (overlapping groups)
    train_groups = set(train_df[group_col].unique())
    val_groups = set(val_df[group_col].unique())
    
    overlap = train_groups.intersection(val_groups)
    if overlap:
        logging.error(f"Fold {fold}: Data leakage detected! {len(overlap)} overlapping groups")
        raise ValueError(f"Data leakage: groups {list(overlap)[:5]}... appear in both splits")
    
    # Calculate statistics
    train_pos_rate = train_df[target_col].mean()
    val_pos_rate = val_df[target_col].mean()
    
    train_patients = train_df[group_col].nunique()
    val_patients = val_df[group_col].nunique()
    
    train_lesions = len(train_df)
    val_lesions = len(val_df)
    
    # Log validation results
    logging.info(
        f"Fold {fold} validation: "
        f"Train: {train_patients} patients, {train_lesions} lesions, "
        f"pos_rate={train_pos_rate:.3f} | "
        f"Val: {val_patients} patients, {val_lesions} lesions, "
        f"pos_rate={val_pos_rate:.3f}"
    )
    
    # Check balance
    rate_diff = abs(train_pos_rate - val_pos_rate)
    if rate_diff > 0.1:
        logging.warning(f"Fold {fold}: Large class imbalance difference: {rate_diff:.3f}")
    
    return {
        'fold': fold,
        'train_patients': train_patients,
        'val_patients': val_patients,
        'train_lesions': train_lesions,
        'val_lesions': val_lesions,
        'train_pos_rate': train_pos_rate,
        'val_pos_rate': val_pos_rate,
        'rate_difference': rate_diff,
        'no_leakage': len(overlap) == 0
    }


def save_splits_to_csv(splits: List[Tuple[pd.DataFrame, pd.DataFrame]],
                      output_dir: str,
                      prefix: str = 'fold') -> None:
    """
    Save cross-validation splits to CSV files.
    
    Args:
        splits: List of (train_df, val_df) tuples
        output_dir: Directory to save CSV files
        prefix: Prefix for CSV filenames
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for fold, (train_df, val_df) in enumerate(splits, 1):
        train_path = output_dir / f"{prefix}_train_fold{fold}.csv"
        val_path = output_dir / f"{prefix}_val_fold{fold}.csv"
        
        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        
        logging.info(f"Saved fold {fold}: {train_path}, {val_path}")


def analyze_split_distribution(splits: List[Tuple[pd.DataFrame, pd.DataFrame]],
                             target_col: str = 'target',
                             group_col: str = 'patient_id',
                             additional_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Analyze the distribution of splits across folds.
    
    Args:
        splits: List of (train_df, val_df) tuples
        target_col: Target column name
        group_col: Group column name
        additional_cols: Additional columns to analyze
        
    Returns:
        DataFrame with split analysis
    """
    analysis = []
    
    for fold, (train_df, val_df) in enumerate(splits, 1):
        # Basic statistics
        fold_stats = {
            'fold': fold,
            'train_samples': len(train_df),
            'val_samples': len(val_df),
            'train_patients': train_df[group_col].nunique(),
            'val_patients': val_df[group_col].nunique(),
            'train_pos_rate': train_df[target_col].mean(),
            'val_pos_rate': val_df[target_col].mean()
        }
        
        # Additional column analysis
        if additional_cols:
            for col in additional_cols:
                if col in train_df.columns:
                    train_dist = train_df[col].value_counts(normalize=True).to_dict()
                    val_dist = val_df[col].value_counts(normalize=True).to_dict()
                    
                    for value in set(list(train_dist.keys()) + list(val_dist.keys())):
                        fold_stats[f'train_{col}_{value}'] = train_dist.get(value, 0)
                        fold_stats[f'val_{col}_{value}'] = val_dist.get(value, 0)
        
        analysis.append(fold_stats)
    
    analysis_df = pd.DataFrame(analysis)
    
    # Add summary statistics
    numeric_cols = analysis_df.select_dtypes(include=[np.number]).columns
    summary_stats = analysis_df[numeric_cols].agg(['mean', 'std', 'min', 'max'])
    
    logging.info("Split Analysis Summary:")
    logging.info(f"\n{summary_stats}")
    
    return analysis_df


def create_holdout_test_split(df: pd.DataFrame,
                             test_size: float = 0.15,
                             target_col: str = 'target',
                             group_col: str = 'patient_id',
                             stratify_cols: Optional[List[str]] = None,
                             seed: int = 2022) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create a holdout test set for final evaluation.
    
    Args:
        df: Complete dataset
        test_size: Proportion for test set
        target_col: Target column
        group_col: Group column (patients)
        stratify_cols: Additional columns for stratification
        seed: Random seed
        
    Returns:
        Tuple of (development_df, test_df)
    """
    logging.info(f"Creating holdout test split ({test_size:.1%} for test)")
    
    # Get patient-level data
    group_cols = [group_col, target_col]
    if stratify_cols:
        group_cols.extend(stratify_cols)
    
    patient_data = df.groupby(group_col).agg(
        dict(
            [(target_col, 'max')] +
            ([(col, 'first') for col in stratify_cols] if stratify_cols else [])
        )
    ).reset_index()
    
    # Create stratification variable
    if stratify_cols:
        strat_values = [patient_data[target_col].astype(str)]
        for col in stratify_cols:
            strat_values.append(patient_data[col].astype(str))
        stratify_var = pd.Series(['_'.join(vals) for vals in zip(*strat_values)])
    else:
        stratify_var = patient_data[target_col]
    
    # Split patients
    dev_patients, test_patients = train_test_split(
        patient_data[group_col],
        test_size=test_size,
        stratify=stratify_var,
        random_state=seed
    )
    
    # Create DataFrames
    dev_df = df[df[group_col].isin(dev_patients)].reset_index(drop=True)
    test_df = df[df[group_col].isin(test_patients)].reset_index(drop=True)
    
    # Validate split
    dev_pos_rate = dev_df[target_col].mean()
    test_pos_rate = test_df[target_col].mean()
    
    logging.info(
        f"Holdout split created: "
        f"Dev: {len(dev_patients)} patients, {len(dev_df)} lesions, "
        f"pos_rate={dev_pos_rate:.3f} | "
        f"Test: {len(test_patients)} patients, {len(test_df)} lesions, "
        f"pos_rate={test_pos_rate:.3f}"
    )
    
    return dev_df, test_df


def create_nested_cv_splits(df: pd.DataFrame,
                           outer_folds: int = 5,
                           inner_folds: int = 4,
                           target_col: str = 'target',
                           group_col: str = 'patient_id',
                           seed: int = 2022) -> Dict[int, Dict[str, Any]]:
    """
    Create nested cross-validation splits for hyperparameter tuning.
    
    Args:
        df: Dataset
        outer_folds: Number of outer folds
        inner_folds: Number of inner folds
        target_col: Target column
        group_col: Group column
        seed: Random seed
        
    Returns:
        Nested dictionary with outer and inner splits
    """
    logging.info(f"Creating nested CV: {outer_folds} outer × {inner_folds} inner folds")
    
    # Create outer splits
    outer_splits = create_patient_splits(
        df, n_folds=outer_folds, stratify_col=target_col, 
        group_col=group_col, seed=seed
    )
    
    nested_splits = {}
    
    for outer_fold, (train_dev_df, test_df) in enumerate(outer_splits, 1):
        # Create inner splits on training data
        inner_splits = create_patient_splits(
            train_dev_df, n_folds=inner_folds, stratify_col=target_col,
            group_col=group_col, seed=seed + outer_fold
        )
        
        nested_splits[outer_fold] = {
            'test': test_df,
            'inner_splits': inner_splits
        }
        
        logging.info(
            f"Outer fold {outer_fold}: Test={len(test_df)}, "
            f"Inner training data={len(train_dev_df)}"
        )
    
    return nested_splits