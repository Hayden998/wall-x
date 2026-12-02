"""Wall-X dual-head inference SDK. Importing this module does not load a model."""

from wall_x.inference.cerebellum.config import WallXEngineConfig

from .policy import WallXDualHeadPolicy

__all__ = ["WallXDualHeadPolicy", "WallXEngineConfig"]
