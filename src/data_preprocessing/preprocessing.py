"""
Data preprocessing utilities for melanoma diagnosis framework.
"""

import os
import logging
import shutil
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional, Union
import pandas as pd
import numpy as np
from PIL import Image, ImageOps
import cv2
from tqdm import tqdm
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

import albumentations as A
from albumentations.pytorch import ToTensorV2


def preprocess_images(input_dir: str,
                     output_dir: str,
                     target_size: Tuple[int, int] = (256, 256),
                     quality: int = 95,
                     preserve_aspect_ratio: bool = True,
                     num_workers: int = 4,
                     overwrite: bool = False) -> Dict[str, Any]:
    """
    Preprocess dermoscopic images for training.
    
    Args:
        input_dir: Directory containing raw images
        output_dir: Directory to save processed images
        target_size: Target image size (width, height)
        quality: JPEG quality (1-100)
        preserve_aspect_ratio: Whether to preserve aspect ratio
        num_workers: Number of parallel workers
        overwrite: Whether to overwrite existing files
        
    Returns:
        Dictionary with preprocessing statistics
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    image_paths = []
    
    for ext in image_extensions:
        image_paths.extend(input_dir.rglob(f'*{ext}'))
        image_paths.extend(input_dir.rglob(f'*{ext.upper()}'))
    
    logging.info(f"Found {len(image_paths)} images in {input_dir}")
    
    # Filter existing files if not overwriting
    if not overwrite:
        new_image_paths = []
        for img_path in image_paths:
            output_path = output_dir / f"{img_path.stem}.jpg"
            if not output_path.exists():
                new_image_paths.append(img_path)
        
        if len(new_image_paths) < len(image_paths):
            logging.info(f"Skipping {len(image_paths) - len(new_image_paths)} existing files")
        image_paths = new_image_paths
    
    if not image_paths:
        logging.info("No images to process")
        return {'processed': 0, 'errors': 0, 'skipped': len(image_paths)}
    
    # Process images
    stats = {'processed': 0, 'errors': 0, 'skipped': 0}
    
    def process_single_image(img_path):
        try:
            return _process_image(
                img_path, output_dir, target_size, quality, preserve_aspect_ratio
            )
        except Exception as e:
            logging.error(f"Error processing {img_path}: {e}")
            return False
    
    # Use parallel processing
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        results = list(tqdm(
            executor.map(process_single_image, image_paths),
            total=len(image_paths),
            desc="Processing images"
        ))
    
    stats['processed'] = sum(results)
    stats['errors'] = len(results) - stats['processed']
    
    logging.info(
        f"Image preprocessing completed: "
        f"{stats['processed']} processed, {stats['errors']} errors"
    )
    
    return stats


def _process_image(img_path: Path,
                  output_dir: Path,
                  target_size: Tuple[int, int],
                  quality: int,
                  preserve_aspect_ratio: bool) -> bool:
    """Process a single image."""
    try:
        # Load image
        with Image.open(img_path) as img:
            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize image
            if preserve_aspect_ratio:
                # Resize maintaining aspect ratio
                img.thumbnail(target_size, Image.Resampling.LANCZOS)
                
                # Create new image with target size and black background
                new_img = Image.new('RGB', target_size, (0, 0, 0))
                
                # Center the resized image
                x = (target_size[0] - img.width) // 2
                y = (target_size[1] - img.height) // 2
                new_img.paste(img, (x, y))
                img = new_img
            else:
                # Direct resize
                img = img.resize(target_size, Image.Resampling.LANCZOS)
            
            # Save processed image
            output_path = output_dir / f"{img_path.stem}.jpg"
            img.save(output_path, 'JPEG', quality=quality, optimize=True)
            
        return True
        
    except Exception as e:
        logging.error(f"Failed to process {img_path}: {e}")
        return False


def remove_hair_artifacts(image: np.ndarray,
                         kernel_size: int = 17,
                         threshold: int = 10) -> np.ndarray:
    """
    Remove hair artifacts from dermoscopic images using morphological operations.
    
    Args:
        image: Input image as numpy array
        kernel_size: Size of morphological kernel
        threshold: Threshold for hair detection
        
    Returns:
        Image with hair artifacts removed
    """
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # Create kernel for morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    
    # Black hat operation to detect dark lines (hair)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    
    # Threshold to create hair mask
    _, hair_mask = cv2.threshold(blackhat, threshold, 255, cv2.THRESH_BINARY)
    
    # Dilate mask to cover hair completely
    hair_mask = cv2.dilate(hair_mask, kernel, iterations=1)
    
    # Inpaint to remove hair
    result = cv2.inpaint(image, hair_mask, 3, cv2.INPAINT_TELEA)
    
    return result


def normalize_illumination(image: np.ndarray,
                          method: str = 'clahe',
                          clip_limit: float = 2.0) -> np.ndarray:
    """
    Normalize illumination in dermoscopic images.
    
    Args:
        image: Input image as numpy array
        method: Normalization method ('clahe', 'histogram_eq', 'gamma')
        clip_limit: Clip limit for CLAHE
        
    Returns:
        Illumination-normalized image
    """
    if method == 'clahe':
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        
        # Convert back to RGB
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
    elif method == 'histogram_eq':
        # Convert to HSV and equalize V channel
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
        result = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        
    elif method == 'gamma':
        # Gamma correction
        gamma = 1.2
        result = np.power(image / 255.0, gamma) * 255
        result = result.astype(np.uint8)
        
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return result


def augment_dataset(input_dir: str,
                   output_dir: str,
                   csv_file: str,
                   target_col: str = 'target',
                   augment_positive_only: bool = True,
                   augmentations_per_image: int = 5,
                   num_workers: int = 4) -> pd.DataFrame:
    """
    Augment dataset to balance classes.
    
    Args:
        input_dir: Directory containing original images
        output_dir: Directory to save augmented images
        csv_file: CSV file with image metadata
        target_col: Column indicating positive/negative class
        augment_positive_only: Whether to augment only positive class
        augmentations_per_image: Number of augmentations per positive image
        num_workers: Number of parallel workers
        
    Returns:
        Updated DataFrame with augmented samples
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load metadata
    df = pd.read_csv(csv_file)
    
    # Get positive samples
    if augment_positive_only:
        positive_samples = df[df[target_col] == 1].copy()
        samples_to_augment = positive_samples
    else:
        samples_to_augment = df.copy()
    
    logging.info(f"Augmenting {len(samples_to_augment)} images")
    
    # Define augmentation pipeline
    augmentation_pipeline = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.1,
            rotate_limit=45,
            p=0.7
        ),
        A.OneOf([
            A.ElasticTransform(p=0.5),
            A.OpticalDistortion(p=0.5),
            A.GridDistortion(p=0.5),
        ], p=0.3),
        A.OneOf([
            A.GaussNoise(p=0.5),
            A.ISONoise(p=0.5),
        ], p=0.2),
        A.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1,
            p=0.5
        ),
        A.OneOf([
            A.Blur(blur_limit=3, p=0.5),
            A.MotionBlur(blur_limit=3, p=0.5),
        ], p=0.1),
    ])
    
    # Augment images
    augmented_data = []
    
    def augment_single_image(row):
        try:
            image_name = row['image_name']
            if not image_name.endswith('.jpg'):
                image_name += '.jpg'
            
            image_path = input_dir / image_name
            
            if not image_path.exists():
                logging.warning(f"Image not found: {image_path}")
                return []
            
            # Load image
            image = cv2.imread(str(image_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            augmented_rows = []
            
            for aug_idx in range(augmentations_per_image):
                # Apply augmentation
                augmented = augmentation_pipeline(image=image)
                aug_image = augmented['image']
                
                # Save augmented image
                aug_filename = f"{Path(image_name).stem}_aug{aug_idx}.jpg"
                aug_path = output_dir / aug_filename
                
                aug_image_bgr = cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(aug_path), aug_image_bgr)
                
                # Create new row
                new_row = row.copy()
                new_row['image_name'] = Path(aug_filename).stem
                new_row['is_augmented'] = True
                new_row['original_image'] = Path(image_name).stem
                
                augmented_rows.append(new_row)
            
            return augmented_rows
            
        except Exception as e:
            logging.error(f"Error augmenting {row['image_name']}: {e}")
            return []
    
    # Process with parallel workers
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        results = list(tqdm(
            executor.map(augment_single_image, [row for _, row in samples_to_augment.iterrows()]),
            total=len(samples_to_augment),
            desc="Augmenting images"
        ))
    
    # Flatten results
    for result in results:
        augmented_data.extend(result)
    
    # Create augmented DataFrame
    augmented_df = pd.DataFrame(augmented_data)
    
    # Add augmentation flag to original data
    df['is_augmented'] = False
    df['original_image'] = df['image_name']
    
    # Combine original and augmented data
    final_df = pd.concat([df, augmented_df], ignore_index=True)
    
    logging.info(
        f"Augmentation completed: {len(augmented_data)} new samples created. "
        f"Total dataset size: {len(final_df)}"
    )
    
    return final_df


def clean_dataset(df: pd.DataFrame,
                 image_dir: str,
                 remove_missing_images: bool = True,
                 remove_duplicates: bool = True,
                 min_image_size: Tuple[int, int] = (50, 50),
                 max_image_size: Tuple[int, int] = (5000, 5000)) -> pd.DataFrame:
    """
    Clean dataset by removing invalid samples.
    
    Args:
        df: DataFrame with image metadata
        image_dir: Directory containing images
        remove_missing_images: Whether to remove rows with missing images
        remove_duplicates: Whether to remove duplicate image names
        min_image_size: Minimum valid image size
        max_image_size: Maximum valid image size
        
    Returns:
        Cleaned DataFrame
    """
    initial_size = len(df)
    image_dir = Path(image_dir)
    
    logging.info(f"Cleaning dataset: {initial_size} initial samples")
    
    # Remove duplicates
    if remove_duplicates:
        if 'image_name' in df.columns:
            before_dedup = len(df)
            df = df.drop_duplicates(subset=['image_name']).reset_index(drop=True)
            removed_dups = before_dedup - len(df)
            if removed_dups > 0:
                logging.info(f"Removed {removed_dups} duplicate image names")
    
    # Check for missing images and validate sizes
    if remove_missing_images:
        valid_indices = []
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Validating images"):
            image_name = row.get('image_name', '')
            
            # Add extension if missing
            if not image_name.endswith(('.jpg', '.jpeg', '.png')):
                image_name += '.jpg'
            
            image_path = image_dir / image_name
            
            if not image_path.exists():
                continue
            
            try:
                # Check image properties
                with Image.open(image_path) as img:
                    width, height = img.size
                    
                    # Check size constraints
                    if (width < min_image_size[0] or height < min_image_size[1] or
                        width > max_image_size[0] or height > max_image_size[1]):
                        logging.warning(f"Invalid size {width}x{height}: {image_name}")
                        continue
                
                valid_indices.append(idx)
                
            except Exception as e:
                logging.warning(f"Could not validate {image_name}: {e}")
                continue
        
        # Filter to valid indices
        df = df.iloc[valid_indices].reset_index(drop=True)
        removed_invalid = initial_size - len(df)
        
        if removed_invalid > 0:
            logging.info(f"Removed {removed_invalid} invalid/missing images")
    
    # Additional data cleaning
    df = _clean_metadata_columns(df)
    
    final_size = len(df)
    logging.info(f"Dataset cleaning completed: {final_size} samples ({initial_size - final_size} removed)")
    
    return df


def _clean_metadata_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Clean metadata columns in the DataFrame."""
    df_clean = df.copy()
    
    # Clean age column
    if 'age' in df_clean.columns:
        # Convert to numeric, replacing invalid values with NaN
        df_clean['age'] = pd.to_numeric(df_clean['age'], errors='coerce')
        
        # Remove unrealistic ages
        df_clean.loc[(df_clean['age'] < 0) | (df_clean['age'] > 120), 'age'] = np.nan
    
    # Clean sex column
    if 'sex' in df_clean.columns:
        # Standardize sex values
        sex_mapping = {
            'male': 'male', 'm': 'male', 'M': 'male', 'Male': 'male',
            'female': 'female', 'f': 'female', 'F': 'female', 'Female': 'female'
        }
        df_clean['sex'] = df_clean['sex'].map(sex_mapping)
    
    # Clean anatomical site column
    if 'anatom_site_general' in df_clean.columns:
        # Standardize anatomical site names
        site_mapping = {
            'head/neck': 'head/neck',
            'upper extremity': 'upper extremity',
            'lower extremity': 'lower extremity',
            'torso': 'torso',
            'palms/soles': 'palms/soles',
            'oral/genital': 'oral/genital'
        }
        
        # Apply mapping with case-insensitive matching
        df_clean['anatom_site_general'] = df_clean['anatom_site_general'].str.lower()
        df_clean['anatom_site_general'] = df_clean['anatom_site_general'].map(site_mapping)
        
        # Mark unmapped values as 'unknown'
        df_clean['anatom_site_general'] = df_clean['anatom_site_general'].fillna('unknown')
    
    return df_clean


def create_data_splits(df: pd.DataFrame,
                      output_dir: str,
                      split_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create train/validation/test splits according to configuration.
    
    Args:
        df: DataFrame with data
        output_dir: Directory to save split files
        split_config: Configuration for splits
        
    Returns:
        Dictionary with split information
    """
    from .data_splits import create_patient_splits, save_splits_to_csv, create_holdout_test_split
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    split_type = split_config.get('type', 'patient_cv')
    
    if split_type == 'patient_cv':
        # Patient-level cross-validation
        splits = create_patient_splits(
            df,
            n_folds=split_config.get('n_folds', 5),
            stratify_col=split_config.get('target_col', 'target'),
            group_col=split_config.get('group_col', 'patient_id'),
            seed=split_config.get('seed', 2022)
        )
        
        # Save splits
        save_splits_to_csv(splits, output_dir, prefix='patient')
        
        return {
            'split_type': 'patient_cv',
            'n_folds': len(splits),
            'output_dir': str(output_dir)
        }
    
    elif split_type == 'holdout':
        # Create holdout test set
        dev_df, test_df = create_holdout_test_split(
            df,
            test_size=split_config.get('test_size', 0.15),
            target_col=split_config.get('target_col', 'target'),
            group_col=split_config.get('group_col', 'patient_id'),
            seed=split_config.get('seed', 2022)
        )
        
        # Save holdout splits
        dev_df.to_csv(output_dir / 'development.csv', index=False)
        test_df.to_csv(output_dir / 'test.csv', index=False)
        
        # Create CV splits on development set
        dev_splits = create_patient_splits(
            dev_df,
            n_folds=split_config.get('n_folds', 5),
            stratify_col=split_config.get('target_col', 'target'),
            group_col=split_config.get('group_col', 'patient_id'),
            seed=split_config.get('seed', 2022)
        )
        
        save_splits_to_csv(dev_splits, output_dir, prefix='dev')
        
        return {
            'split_type': 'holdout',
            'development_size': len(dev_df),
            'test_size': len(test_df),
            'n_cv_folds': len(dev_splits),
            'output_dir': str(output_dir)
        }
    
    else:
        raise ValueError(f"Unknown split type: {split_type}")


def analyze_dataset(df: pd.DataFrame,
                   image_dir: Optional[str] = None,
                   target_col: str = 'target',
                   group_col: str = 'patient_id') -> Dict[str, Any]:
    """
    Analyze dataset characteristics and generate summary statistics.
    
    Args:
        df: DataFrame with dataset
        image_dir: Optional directory with images for size analysis
        target_col: Target column name
        group_col: Group column name
        
    Returns:
        Dictionary with analysis results
    """
    analysis = {}
    
    # Basic statistics
    analysis['total_samples'] = len(df)
    analysis['unique_patients'] = df[group_col].nunique() if group_col in df.columns else None
    
    # Target distribution
    if target_col in df.columns:
        target_dist = df[target_col].value_counts().to_dict()
        analysis['target_distribution'] = target_dist
        analysis['positive_rate'] = df[target_col].mean()
    
    # Patient-level statistics
    if group_col in df.columns:
        patient_stats = df.groupby(group_col).agg({
            target_col: ['count', 'sum'] if target_col in df.columns else ['count']
        }).reset_index()
        
        if target_col in df.columns:
            patient_stats.columns = [group_col, 'lesion_count', 'positive_lesions']
            patient_stats['has_melanoma'] = patient_stats['positive_lesions'] > 0
            
            analysis['patients_with_melanoma'] = patient_stats['has_melanoma'].sum()
            analysis['avg_lesions_per_patient'] = patient_stats['lesion_count'].mean()
            analysis['lesions_per_patient_dist'] = patient_stats['lesion_count'].describe().to_dict()
    
    # Metadata analysis
    metadata_cols = ['age', 'sex', 'anatom_site_general']
    for col in metadata_cols:
        if col in df.columns:
            if col == 'age':
                analysis[f'{col}_stats'] = df[col].describe().to_dict()
            else:
                analysis[f'{col}_distribution'] = df[col].value_counts().to_dict()
    
    # Image analysis
    if image_dir:
        image_analysis = _analyze_images(df, image_dir)
        analysis['image_analysis'] = image_analysis
    
    return analysis


def _analyze_images(df: pd.DataFrame, image_dir: str) -> Dict[str, Any]:
    """Analyze image properties in the dataset."""
    image_dir = Path(image_dir)
    
    sizes = []
    missing_count = 0
    
    sample_size = min(1000, len(df))  # Analyze subset for efficiency
    sample_df = df.sample(n=sample_size, random_state=42)
    
    for _, row in tqdm(sample_df.iterrows(), total=len(sample_df), desc="Analyzing images"):
        image_name = row.get('image_name', '')
        if not image_name.endswith(('.jpg', '.jpeg', '.png')):
            image_name += '.jpg'
        
        image_path = image_dir / image_name
        
        if image_path.exists():
            try:
                with Image.open(image_path) as img:
                    sizes.append(img.size)
            except Exception:
                missing_count += 1
        else:
            missing_count += 1
    
    if sizes:
        widths, heights = zip(*sizes)
        return {
            'sample_size': len(sizes),
            'missing_images': missing_count,
            'width_stats': {
                'mean': np.mean(widths),
                'std': np.std(widths),
                'min': np.min(widths),
                'max': np.max(widths)
            },
            'height_stats': {
                'mean': np.mean(heights),
                'std': np.std(heights),
                'min': np.min(heights),
                'max': np.max(heights)
            },
            'common_sizes': dict(Counter(sizes).most_common(10))
        }
    else:
        return {'error': 'No valid images found'}


def prepare_competition_data(input_csv: str,
                           image_dir: str,
                           output_dir: str,
                           config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Complete data preparation pipeline for competition format.
    
    Args:
        input_csv: Path to input CSV file
        image_dir: Directory containing images
        output_dir: Directory for processed outputs
        config: Configuration dictionary
        
    Returns:
        Dictionary with preparation results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logging.info("Starting complete data preparation pipeline")
    
    # Load data
    df = pd.read_csv(input_csv)
    logging.info(f"Loaded {len(df)} samples from {input_csv}")
    
    # Clean dataset
    df_clean = clean_dataset(
        df, image_dir,
        remove_missing_images=config.get('remove_missing', True),
        remove_duplicates=config.get('remove_duplicates', True)
    )
    
    # Analyze dataset
    analysis = analyze_dataset(df_clean, image_dir)
    
    # Save analysis report
    import json
    with open(output_dir / 'dataset_analysis.json', 'w') as f:
        json.dump(analysis, f, indent=2, default=str)
    
    # Preprocess images
    processed_image_dir = output_dir / 'processed_images'
    if config.get('preprocess_images', True):
        preprocess_stats = preprocess_images(
            image_dir, processed_image_dir,
            target_size=config.get('image_size', (256, 256)),
            num_workers=config.get('num_workers', 4)
        )
    else:
        preprocess_stats = {'skipped': True}
    
    # Create augmented dataset if requested
    if config.get('augment_data', False):
        augmented_df = augment_dataset(
            processed_image_dir if config.get('preprocess_images', True) else image_dir,
            output_dir / 'augmented_images',
            input_csv,
            target_col=config.get('target_col', 'target'),
            augmentations_per_image=config.get('augmentations_per_image', 3)
        )
        
        # Save augmented dataset
        augmented_df.to_csv(output_dir / 'augmented_dataset.csv', index=False)
        df_final = augmented_df
    else:
        df_final = df_clean
    
    # Create data splits
    split_results = create_data_splits(
        df_final, output_dir / 'splits', config.get('split_config', {})
    )
    
    # Save final cleaned dataset
    df_final.to_csv(output_dir / 'cleaned_dataset.csv', index=False)
    
    # Compile results
    results = {
        'input_samples': len(df),
        'cleaned_samples': len(df_clean),
        'final_samples': len(df_final),
        'preprocessing_stats': preprocess_stats,
        'split_results': split_results,
        'dataset_analysis': analysis,
        'output_directory': str(output_dir)
    }
    
    # Save preparation summary
    with open(output_dir / 'preparation_summary.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    logging.info("Data preparation pipeline completed successfully")
    return results


def validate_dataset_integrity(df: pd.DataFrame,
                              image_dir: str,
                              required_columns: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Validate dataset integrity and identify potential issues.
    
    Args:
        df: DataFrame to validate
        image_dir: Directory containing images
        required_columns: List of required column names
        
    Returns:
        Dictionary with validation results
    """
    validation_results = {'errors': [], 'warnings': [], 'summary': {}}
    
    # Check required columns
    if required_columns:
        missing_cols = set(required_columns) - set(df.columns)
        if missing_cols:
            validation_results['errors'].append(f"Missing required columns: {missing_cols}")
    
    # Check for empty DataFrame
    if len(df) == 0:
        validation_results['errors'].append("Dataset is empty")
        return validation_results
    
    # Validate image files
    if 'image_name' in df.columns:
        missing_images = []
        for image_name in df['image_name'].unique():
            if not image_name.endswith(('.jpg', '.jpeg', '.png')):
                image_name += '.jpg'
            
            image_path = Path(image_dir) / image_name
            if not image_path.exists():
                missing_images.append(image_name)
        
        if missing_images:
            validation_results['warnings'].append(
                f"{len(missing_images)} missing image files (first 5): {missing_images[:5]}"
            )
    
    # Check target distribution
    if 'target' in df.columns:
        target_dist = df['target'].value_counts()
        if len(target_dist) != 2:
            validation_results['warnings'].append("Target column does not have exactly 2 classes")
        
        minority_class_ratio = target_dist.min() / len(df)
        if minority_class_ratio < 0.01:
            validation_results['warnings'].append(
                f"Severe class imbalance: minority class is {minority_class_ratio:.1%}"
            )
    
    # Check for data leakage potential
    if 'patient_id' in df.columns:
        patient_lesion_counts = df['patient_id'].value_counts()
        patients_with_multiple_lesions = (patient_lesion_counts > 1).sum()
        
        validation_results['summary']['patients_with_multiple_lesions'] = patients_with_multiple_lesions
        
        if patients_with_multiple_lesions > 0:
            validation_results['warnings'].append(
                f"{patients_with_multiple_lesions} patients have multiple lesions. "
                "Ensure patient-level splits to avoid data leakage."
            )
    
    # Summary statistics
    validation_results['summary'].update({
        'total_samples': len(df),
        'total_patients': df['patient_id'].nunique() if 'patient_id' in df.columns else None,
        'class_distribution': df['target'].value_counts().to_dict() if 'target' in df.columns else None,
        'missing_values': df.isnull().sum().to_dict()
    })
    
    return validation_results