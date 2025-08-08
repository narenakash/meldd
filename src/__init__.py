"""
Melanoma Diagnosis Framework

A two-stage deep learning framework for evidence-driven differential diagnosis 
of malignant melanoma using CNNs and transformers.

Authors: Akash et al.
"""

__version__ = "1.0.0"
__author__ = "Akash et al."

from .stage1_cnn import models as cnn_models
from .stage2_transformer import models as transformer_models