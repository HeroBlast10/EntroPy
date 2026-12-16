"""Model registry. Importing this package registers every model."""
from alpha.models import linear  # noqa: F401  (registers ew, ridge)
from alpha.models.base import MODEL_REGISTRY, FoldData, Model, build_model, monthly_ic_matrix, register_model

__all__ = ["MODEL_REGISTRY", "FoldData", "Model", "build_model", "monthly_ic_matrix", "register_model"]
