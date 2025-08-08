"""
Dataset classes for Stage 2 transformer training.
"""

import pandas as pd
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from pathlib import Path
from typing import Dict, List, Any, Tuple
from ast import literal_eval
import logging

from ..stage1_cnn.extract_features import load_features


class PatientDataset(Dataset):
    """Dataset for patient-level melanoma diagnosis."""
    
    def __init__(self,
                 csv_file: str,
                 features_dir: str,
                 max_lesions: int = 50,
                 feature_dim: int = 2208):
        """
        Args:
            csv_file: Path to CSV file with patient data
            features_dir: Directory containing extracted CNN features
            max_lesions: Maximum number of lesions per patient
            feature_dim: Dimension of CNN features
        """
        self.df = pd.read_csv(csv_file)
        self.features_dir = Path(features_dir)
        self.max_lesions = max_lesions
        self.feature_dim = feature_dim
        
        # Validate CSV format
        required_cols = ['patient_id', 'images', 'targets', 'bag_target']
        for col in required_cols:
            if col not in self.df.columns:
                raise ValueError(f"Missing required column: {col}")
        
        # Process image lists and targets
        self._process_data()
        
    def _process_data(self):
        """Process the dataframe to extract image lists and targets."""
        processed_data = []
        
        for idx, row in self.df.iterrows():
            try:
                # Parse image names and targets
                if isinstance(row['images'], str):
                    images = literal_eval(row['images'])
                    targets = literal_eval(row['targets'])
                else:
                    images = row['images']
                    targets = row['targets']
                
                # Remove duplicates while preserving order
                unique_images = []
                unique_targets = []
                seen = set()
                
                for img, tgt in zip(images, targets):
                    if img not in seen:
                        unique_images.append(img)
                        unique_targets.append(tgt)
                        seen.add(img)
                
                # Limit to max_lesions
                if len(unique_images) > self.max_lesions:
                    unique_images = unique_images[:self.max_lesions]
                    unique_targets = unique_targets[:self.max_lesions]
                
                processed_data.append({
                    'patient_id': row['patient_id'],
                    'images': unique_images,
                    'lesion_targets': unique_targets,
                    'patient_target': row['bag_target'],
                    'num_lesions': len(unique_images)
                })
                
            except Exception as e:
                logging.warning(f"Error processing row {idx}: {e}")
                continue
        
        self.processed_data = processed_data
        
    def __len__(self) -> int:
        return len(self.processed_data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        data = self.processed_data[idx]
        
        # Load features
        try:
            features = load_features(self.features_dir, data['images'])
        except FileNotFoundError as e:
            logging.error(f"Missing features for patient {data['patient_id']}: {e}")
            # Return zero features as fallback
            features = torch.zeros(len(data['images']), self.feature_dim)
        
        # Create tensors
        lesion_targets = torch.tensor(data['lesion_targets'], dtype=torch.long)
        patient_target = torch.tensor(data['patient_target'], dtype=torch.long)
        
        # Create mask (1 for real lesions, 0 for padding)
        mask = torch.ones(len(data['images']), dtype=torch.bool)
        
        return {
            'patient_id': data['patient_id'],
            'features': features,
            'lesion_targets': lesion_targets,
            'patient_target': patient_target,
            'mask': mask,
            'num_lesions': data['num_lesions']
        }


def collate_patient_data(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """
    Collate function for patient data with variable sequence lengths.
    
    Args:
        batch: List of patient data dictionaries
        
    Returns:
        Batched and padded data
    """
    # Separate the data
    patient_ids = [item['patient_id'] for item in batch]
    features = [item['features'] for item in batch]
    lesion_targets = [item['lesion_targets'] for item in batch]
    patient_targets = torch.stack([item['patient_target'] for item in batch])
    masks = [item['mask'] for item in batch]
    num_lesions = [item['num_lesions'] for item in batch]
    
    # Pad sequences
    padded_features = pad_sequence(features, batch_first=True, padding_value=0.0)
    padded_lesion_targets = pad_sequence(lesion_targets, batch_first=True, padding_value=0)
    padded_masks = pad_sequence(masks, batch_first=True, padding_value=False)
    
    return {
        'patient_ids': patient_ids,
        'features': padded_features,
        'lesion_targets': padded_lesion_targets,
        'patient_target': patient_targets,
        'mask': padded_masks,
        'num_lesions': num_lesions
    }


def create_patient_data(lesion_csv: str,
                       output_csv: str,
                       patient_col: str = 'patient_id',
                       image_col: str = 'image_name',
                       target_col: str = 'target') -> None:
    """
    Create patient-level data from lesion-level CSV.
    
    Args:
        lesion_csv: Path to lesion-level CSV file
        output_csv: Path to save patient-level CSV file
        patient_col: Column name for patient ID
        image_col: Column name for image name
        target_col: Column name for target
    """
    df = pd.read_csv(lesion_csv)
    
    # Group by patient
    patient_data = []
    
    for patient_id, group in df.groupby(patient_col):
        images = group[image_col].tolist()
        targets = group[target_col].tolist()
        
        # Patient-level target (1 if any lesion is melanoma, 0 otherwise)
        patient_target = 1 if any(targets) else 0
        
        patient_data.append({
            'patient_id': patient_id,
            'images': images,
            'targets': targets,
            'bag_target': patient_target,
            'num_lesions': len(images)
        })
    
    # Create DataFrame and save
    patient_df = pd.DataFrame(patient_data)
    patient_df.to_csv(output_csv, index=False)
    
    print(f"Created patient-level data: {len(patient_df)} patients")
    print(f"Positive patients: {patient_df['bag_target'].sum()}")
    print(f"Saved to: {output_csv}")


def get_patient_splits(csv_file: str,
                      n_folds: int = 5,
                      seed: int = 2022) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Create patient-level stratified k-fold splits.
    
    Args:
        csv_file: Path to patient-level CSV file
        n_folds: Number of folds
        seed: Random seed
        
    Returns:
        List of (train_df, val_df) tuples
    """
    from sklearn.model_selection import StratifiedKFold
    
    df = pd.read_csv(csv_file)
    
    # Create stratified splits based on patient-level targets
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    splits = []
    for train_idx, val_idx in skf.split(df, df['bag_target']):
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)
        splits.append((train_df, val_df))
    
    return splits


def create_patient_fold_csvs(input_csv: str,
                            output_dir: str,
                            n_folds: int = 5,
                            seed: int = 2022) -> None:
    """
    Create patient-level fold CSV files.
    
    Args:
        input_csv: Path to patient-level CSV file
        output_dir: Directory to save fold CSV files
        n_folds: Number of folds
        seed: Random seed
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    splits = get_patient_splits(input_csv, n_folds, seed)
    
    for fold, (train_df, val_df) in enumerate(splits, 1):
        train_df.to_csv(output_dir / f'patient_train_fold{fold}.csv', index=False)
        val_df.to_csv(output_dir / f'patient_val_fold{fold}.csv', index=False)
    
    print(f"Created {n_folds} patient-level fold CSV files in {output_dir}")


class PatientDatasetWithMetadata(PatientDataset):
    """Extended patient dataset with metadata (age, sex, anatomical site)."""
    
    def __init__(self, *args, use_metadata: bool = True, **kwargs):
        self.use_metadata = use_metadata
        super().__init__(*args, **kwargs)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        data = super().__getitem__(idx)
        
        if self.use_metadata:
            row = self.df.iloc[idx]
            
            # Add metadata if available
            metadata = []
            
            # Age (normalized to 0-1 range, assuming 0-100 years)
            if 'age' in row and pd.notna(row['age']):
                age_norm = min(row['age'] / 100.0, 1.0)
                metadata.append(age_norm)
            else:
                metadata.append(0.5)  # Default middle age
            
            # Sex (0 for female, 1 for male)
            if 'sex' in row and pd.notna(row['sex']):
                sex_encoded = 1.0 if row['sex'].lower() in ['male', 'm', '1'] else 0.0
                metadata.append(sex_encoded)
            else:
                metadata.append(0.5)  # Default unknown
            
            # Anatomical site (one-hot encoded for common sites)
            site_encoding = [0.0] * 7  # Default for 7 common anatomical sites
            if 'anatom_site_general' in row and pd.notna(row['anatom_site_general']):
                site_map = {
                    'head/neck': 0, 'upper extremity': 1, 'lower extremity': 2,
                    'torso': 3, 'palms/soles': 4, 'oral/genital': 5, 'unknown': 6
                }
                site = row['anatom_site_general'].lower()
                if site in site_map:
                    site_encoding[site_map[site]] = 1.0
                else:
                    site_encoding[6] = 1.0  # unknown
            else:
                site_encoding[6] = 1.0  # unknown
            
            metadata.extend(site_encoding)
            data['metadata'] = torch.tensor(metadata, dtype=torch.float32)
        
        return data