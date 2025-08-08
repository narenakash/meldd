#!/usr/bin/env python3
"""
Training script for Stage 1 CNN models.
"""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils import load_config, setup_logging, set_seed, create_directories
from src.stage1_cnn.train import train_stage1
from src.stage1_cnn.dataset import create_fold_csvs


def main():
    parser = argparse.ArgumentParser(description="Train Stage 1 CNN models")
    parser.add_argument("--config", type=str, default="configs/config.yaml",
                        help="Path to configuration file")
    parser.add_argument("--fold", type=int, choices=[1, 2, 3, 4, 5],
                        help="Fold number to train (1-5)")
    parser.add_argument("--data-csv", type=str, required=True,
                        help="Path to lesion-level CSV file")
    parser.add_argument("--image-dir", type=str, required=True,
                        help="Directory containing images")
    parser.add_argument("--create-folds", action="store_true",
                        help="Create fold CSV files before training")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup logging
    setup_logging(config['system']['logging_level'])
    logging.info("Starting Stage 1 CNN training")
    
    # Set seed
    set_seed(config['system']['seed'])
    
    # Create directories
    create_directories(config)
    
    # Create fold CSV files if requested
    if args.create_folds:
        logging.info("Creating fold CSV files")
        fold_dir = Path("data/folds")
        create_fold_csvs(args.data_csv, fold_dir, 
                        config['stage1']['training']['fold_cv'],
                        config['system']['seed'])
        fold_csvs_created = True
    else:
        fold_csvs_created = False
    
    # Train specific fold or all folds
    if args.fold:
        folds_to_train = [args.fold]
    else:
        folds_to_train = list(range(1, config['stage1']['training']['fold_cv'] + 1))
    
    # Train models
    for fold in folds_to_train:
        logging.info(f"Training fold {fold}")
        
        # Determine CSV paths
        if fold_csvs_created:
            train_csv = f"data/folds/train_fold{fold}.csv"
            val_csv = f"data/folds/val_fold{fold}.csv"
        else:
            # Assume CSV files already exist
            train_csv = f"data/train_fold{fold}.csv"
            val_csv = f"data/val_fold{fold}.csv"
        
        # Check if CSV files exist
        if not Path(train_csv).exists() or not Path(val_csv).exists():
            logging.error(f"CSV files not found for fold {fold}")
            logging.error(f"Expected: {train_csv}, {val_csv}")
            continue
        
        try:
            best_model_path = train_stage1(
                config, fold, train_csv, val_csv, args.image_dir
            )
            logging.info(f"Fold {fold} completed. Best model: {best_model_path}")
            
        except Exception as e:
            logging.error(f"Error training fold {fold}: {e}")
            continue
    
    logging.info("Stage 1 training completed")


if __name__ == "__main__":
    main()