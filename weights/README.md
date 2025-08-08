# Model Weights Directory

This directory contains the trained model weights for both stages of the MelDD melanoma diagnosis framework.

## Structure

```
weights/
├── stage1/                 # CNN model weights
│   ├── fold_1/
│   │   ├── best_model_fold1_epoch15.pth
│   │   └── last_model_fold1.pth
│   ├── fold_2/
│   │   └── ...
│   └── ...
└── stage2/                 # Transformer model weights
    ├── fold_1/
    │   ├── best_model_epoch34_auc0.8542.ckpt
    │   └── last_model.ckpt
    ├── fold_2/
    │   └── ...
    └── ...
```

## File Types

### Stage 1 (CNN) Weights
- **Format**: PyTorch state dict (.pth)
- **Content**: CNN model parameters for lesion feature extraction
- **Size**: ~80-170 MB per model (depending on backbone)

### Stage 2 (Transformer) Weights
- **Format**: PyTorch Lightning checkpoint (.ckpt)
- **Content**: Complete model state including optimizer, scheduler, and metrics
- **Size**: ~1-5 MB per model

## Model Naming Convention

### Stage 1
- `best_model_fold{N}_epoch{E}.pth`: Best model based on validation AUC
- `last_model_fold{N}.pth`: Final model from last training epoch

### Stage 2
- `best_model_epoch{E}_auc{score}.ckpt`: Best model based on validation AUC
- `last_model.ckpt`: Final model from last training epoch

## Usage

### Loading Stage 1 Models
```python
from src.stage1_cnn.models.backbone_models import DenseNet
import torch

# Load model
model = DenseNet(out_dim=1, dropout=0.4)
checkpoint = torch.load('weights/stage1/fold_1/best_model_fold1_epoch15.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
```

### Loading Stage 2 Models
```python
from src.stage2_transformer.models.lightning_module import MelanomaPredictor

# Load model
model = MelanomaPredictor.load_from_checkpoint(
    'weights/stage2/fold_1/best_model_epoch34_auc0.8542.ckpt'
)
model.eval()
```

## Performance Expectations

### Stage 1 (CNN)
- **Validation AUC**: 0.75-0.85
- **Training Time**: 2-6 hours per fold (depending on GPU)
- **Convergence**: Usually within 15-30 epochs

### Stage 2 (Transformer)
- **Validation AUC**: 0.80-0.90
- **Training Time**: 1-3 hours per fold
- **Convergence**: Usually within 50-100 epochs

## Cross-Validation

Each fold represents an independent model trained on different patient subsets:
- **Fold 1-5**: Stratified patient-level splits
- **Ensemble**: Average predictions across all folds for best performance
- **Independence**: No patient appears in multiple folds

## Model Configurations

### Default CNN (DenseNet161)
- **Parameters**: ~28M
- **Feature Dimension**: 2208
- **Input Size**: 256x256 RGB

### Default Transformer
- **Parameters**: ~150K
- **Model Dimension**: 64
- **Attention Heads**: 4
- **Layers**: 4

## Storage Requirements

- **Stage 1**: ~400-850 MB total (5 folds)
- **Stage 2**: ~5-25 MB total (5 folds)
- **Total**: <1 GB for complete framework

## Backup and Versioning

- Keep best models from each training run
- Version models with training date/time
- Backup critical models to external storage
- Document model configurations and performance