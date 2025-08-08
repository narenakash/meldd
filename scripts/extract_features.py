#!/usr/bin/env python3
"""
Feature extraction script using trained CNN models.
"""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.utils import load_config, setup_logging, set_seed
from src.stage1_cnn.extract_features import extract_features_for_fold, extract_features_all_folds


def main():
    parser = argparse.ArgumentParser(description="Extract features using trained CNN models")
    parser.add_argument("--config", type=str, default="configs/config.yaml",
                        help="Path to configuration file")
    parser.add_argument("--fold", type=int, choices=[1, 2, 3, 4, 5],
                        help="Fold number for feature extraction (1-5)")
    parser.add_argument("--model-path", type=str,
                        help="Path to trained model checkpoint")
    parser.add_argument("--image-dirs", type=str, nargs="+", required=True,
                        help="Directories containing images")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Directory to save extracted features")
    parser.add_argument("--models-dir", type=str,
                        help="Directory containing all fold models (alternative to --model-path)")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup logging
    setup_logging(config['system']['logging_level'])
    logging.info("Starting feature extraction")
    
    # Set seed
    set_seed(config['system']['seed'])
    
    # Extract features
    if args.fold and args.model_path:
        # Extract features for specific fold
        logging.info(f"Extracting features for fold {args.fold}")
        extract_features_for_fold(
            config, args.fold, args.model_path, args.image_dirs, args.output_dir
        )
        
    elif args.models_dir:
        # Extract features for all folds
        logging.info("Extracting features for all folds")
        
        # Find all model files
        models_dir = Path(args.models_dir)
        model_paths = {}
        
        for fold in range(1, 6):
            fold_dir = models_dir / f"fold_{fold}"
            if fold_dir.exists():
                # Find best model in fold directory
                model_files = list(fold_dir.glob("best_model*.pth"))
                if model_files:
                    model_paths[fold] = str(model_files[0])
                    logging.info(f"Found model for fold {fold}: {model_files[0]}")
                else:
                    logging.warning(f"No model found for fold {fold}")
        
        if model_paths:
            extract_features_all_folds(config, model_paths, args.image_dirs, args.output_dir)
        else:
            logging.error("No model files found")
            
    else:
        logging.error("Must provide either --fold with --model-path, or --models-dir")
        sys.exit(1)
    
    logging.info("Feature extraction completed")


if __name__ == "__main__":
    main()