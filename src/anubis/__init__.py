"""Method-agnostic data, evaluation and visualisation for cross-dataset integration.

anubis weighs every integration method on the same scale. It never imports a
method: methods hand it embeddings, and it scores and plots them.
"""

__version__ = "0.0.1"

from .metrics import batch_mixing_panel, integration_metrics, per_label_silhouette

__all__ = ["batch_mixing_panel", "integration_metrics", "per_label_silhouette"]
