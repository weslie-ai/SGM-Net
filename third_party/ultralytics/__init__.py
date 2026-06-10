# Adapted runtime components, AGPL-3.0 license

__version__ = "8.3.9"

import os

if not os.environ.get("OMP_NUM_THREADS"):
    os.environ["OMP_NUM_THREADS"] = "1"

__all__ = ("__version__",)
