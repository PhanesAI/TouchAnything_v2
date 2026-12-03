"""TouchAnything v2: video-to-hand tactile contact and relative intensity prediction."""

from .models.checkpoint import load_model, save_clean_checkpoint
from .models.tactile_net import TactileContactNet

__all__ = ["TactileContactNet", "load_model", "save_clean_checkpoint"]
__version__ = "2.0.0"
