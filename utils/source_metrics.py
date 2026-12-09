"""Published metrics, using the original sklearn implementation.

R2 averages station scores. WMAPE keeps the original positive-target mask.
"""
from .metrics import Metrics


def restore_source_predictions(predictions, registry_max):
    result = predictions * registry_max
    result[result < 0] = 0
    return result
