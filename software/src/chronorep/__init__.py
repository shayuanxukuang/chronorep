"""Calibrate source probabilities for two observed well totals."""

from .model import Forecast, ShrinkHalf, fit

__version__ = "0.1.0"
__all__ = ["fit", "ShrinkHalf", "Forecast"]
