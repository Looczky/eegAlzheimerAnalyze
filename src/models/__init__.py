"""
Model Registry for EEG Transformer architectures.

Usage:
    from models import get_model, list_models

    model = get_model("transformer_cnn", n_channels=19, d_model=32, n_heads=2, n_classes=3)
    print(list_models())
"""

from models.transformer import EEGTransformer
from models.transformer_cnn_cls import TransformerCNNCLS
from models.base import EEGLazyDataset, PositionalEncoding
from models.transformer_spatial_graph import SpatialGraphTransformer
from models.simple_cnn import SimpleCNN
from models.transformer_enhanced import EnhancedTransformerCNNCLS
from models.AF_transformer import AFTransformer
from models.AF2 import AF2

# ---------------------------------------------------------------------------
# Registry: add new architectures here
# ---------------------------------------------------------------------------
MODEL_REGISTRY = {
    "transformer": EEGTransformer,
    "transformer_cnn_cls": TransformerCNNCLS,
    "transformer_spatial_graph": SpatialGraphTransformer,
    'simple': SimpleCNN,
    'enhanced': EnhancedTransformerCNNCLS,
    'AFT': AFTransformer,
    'AF2': AF2
}


def get_model(name: str, **kwargs):
    """Instantiate a model by its registry name.

    Args:
        name: Key in MODEL_REGISTRY (e.g. "transformer", "transformer_cnn").
        **kwargs: Forwarded to the model constructor (n_channels, d_model, …).

    Returns:
        An nn.Module instance.

    Raises:
        ValueError: If *name* is not found in the registry.
    """
    if name not in MODEL_REGISTRY:
        available = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model '{name}'. Available: {available}")
    return MODEL_REGISTRY[name](**kwargs)


def list_models():
    """Return a list of registered model names."""
    return list(MODEL_REGISTRY.keys())
