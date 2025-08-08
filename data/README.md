# Data Directory

This directory contains the datasets and extracted features for the melanoma diagnosis framework.

## Expected Structure

```
data/
├── images/
│   ├── train/           # Training images
│   └── test/            # Test images
├── lesion_data.csv      # Lesion-level annotations
├── patient_data.csv     # Patient-level data (generated)
├── folds/              # Cross-validation splits
│   ├── train_fold1.csv
│   ├── val_fold1.csv
│   └── ...
├── patient_folds/      # Patient-level CV splits
│   ├── patient_train_fold1.csv
│   ├── patient_val_fold1.csv
│   └── ...
└── features/           # Extracted CNN features
    ├── fold_1/
    │   ├── ISIC_0000001.pt
    │   └── ...
    └── ...
```

## Data Preparation

1. **Images**: Place dermoscopic images in `images/train/` and `images/test/` directories
2. **Annotations**: Create `lesion_data.csv` with the required format
3. **Preprocessing**: Run the training scripts with `--create-folds` to generate cross-validation splits
4. **Features**: Run feature extraction after Stage 1 training

## File Formats

### lesion_data.csv
- `patient_id`: Unique patient identifier
- `image_name`: Image filename (without .jpg extension)
- `target`: Binary label (0=benign, 1=melanoma)
- `anatom_site_general`: Anatomical site (optional)
- `age`: Patient age (optional)
- `sex`: Patient sex (optional)

### Feature Files
- PyTorch tensor files (.pt) containing CNN features
- One file per image
- Feature dimension depends on CNN backbone (2208 for DenseNet161)

## Dataset Information

- **Total Images**: ~33,000 dermoscopic images
- **Total Patients**: ~2,000 patients
- **Melanoma Rate**: ~1.8% (highly imbalanced)
- **Image Format**: JPG, resized to 256x256 pixels
- **Cross-Validation**: 5-fold stratified by patient

## Notes

- Ensure proper patient-level splits to avoid data leakage
- Features are extracted per fold to maintain independence
- Patient metadata is optional but improves performance