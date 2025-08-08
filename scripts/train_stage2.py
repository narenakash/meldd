#!/usr/bin/env python3
"""
Training script for Stage 2 Transformer models.
"""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils import load_config, setup_logging, set_seed, create_directories
from src.stage2_transformer.train import train_stage2, CrossValidationTrainer
from src.stage2_transformer.dataset import create_patient_data, create_patient_fold_csvs


def main():
    parser = argparse.ArgumentParser(description="Train Stage 2 Transformer models")
    parser.add_argument("--config", type=str, default="configs/config.yaml",
                        help="Path to configuration file")
    parser.add_argument("--fold", type=int, choices=[1, 2, 3, 4, 5],
                        help="Fold number to train (1-5)")
    parser.add_argument("--lesion-csv", type=str,
                        help="Path to lesion-level CSV file (for creating patient data)")
    parser.add_argument("--patient-csv", type=str,
                        help="Path to patient-level CSV file")
    parser.add_argument("--features-dir", type=str, required=True,
                        help="Directory containing extracted CNN features")
    parser.add_argument("--create-patient-data", action="store_true",
                        help="Create patient-level data from lesion-level CSV")
    parser.add_argument("--create-folds", action="store_true",
                        help="Create patient-level fold CSV files")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup logging
    setup_logging(config['system']['logging_level'])
    logging.info("Starting Stage 2 Transformer training")
    
    # Set seed
    set_seed(config['system']['seed'])
    
    # Create directories
    create_directories(config)
    
    # Create patient-level data if requested
    if args.create_patient_data:
        if not args.lesion_csv:
            logging.error("--lesion-csv required when --create-patient-data is used")
            sys.exit(1)
        
        logging.info("Creating patient-level data")
        patient_csv_path = "data/patient_data.csv"
        create_patient_data(args.lesion_csv, patient_csv_path)
        patient_csv = patient_csv_path
    else:
        patient_csv = args.patient_csv
    
    if not patient_csv or not Path(patient_csv).exists():
        logging.error("Patient CSV file not found. Use --patient-csv or --create-patient-data")
        sys.exit(1)
    
    # Create patient-level fold CSV files if requested
    if args.create_folds:
        logging.info("Creating patient-level fold CSV files")
        fold_dir = Path("data/patient_folds")
        create_patient_fold_csvs(patient_csv, fold_dir,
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
    
    # Initialize cross-validation trainer
    cv_trainer = CrossValidationTrainer(config)
    
    # Train models
    for fold in folds_to_train:
        logging.info(f"Training fold {fold}")
        
        # Determine CSV paths
        if fold_csvs_created:
            train_csv = f"data/patient_folds/patient_train_fold{fold}.csv"
            val_csv = f"data/patient_folds/patient_val_fold{fold}.csv"
        else:
            # Assume CSV files already exist
            train_csv = f"data/patient_train_fold{fold}.csv"
            val_csv = f"data/patient_val_fold{fold}.csv"
        
        # Check if CSV files exist
        if not Path(train_csv).exists() or not Path(val_csv).exists():
            logging.error(f"CSV files not found for fold {fold}")
            logging.error(f"Expected: {train_csv}, {val_csv}")
            continue
        
        # Determine features directory for this fold
        fold_features_dir = Path(args.features_dir) / f"fold_{fold}"
        if not fold_features_dir.exists():
            logging.error(f"Features directory not found: {fold_features_dir}")
            continue
        
        # Train fold
        result = cv_trainer.train_fold(fold, train_csv, val_csv, str(fold_features_dir))
        
        if result['status'] == 'success':
            logging.info(f"Fold {fold} completed successfully")
        else:
            logging.error(f"Fold {fold} failed: {result.get('error', 'Unknown error')}")
    
    # Print summary
    summary = cv_trainer.get_summary()
    logging.info("Training Summary:")
    logging.info(f"Total folds: {summary['total_folds']}")
    logging.info(f"Successful folds: {summary['successful_folds']}")
    logging.info(f"Failed folds: {summary['failed_folds']}")
    logging.info(f"Success rate: {summary['success_rate']:.2%}")
    
    logging.info("Stage 2 training completed")


if __name__ == "__main__":
    main()