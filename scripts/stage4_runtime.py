"""Load project-local LightGBM and optionally select an ABI-compatible CPU torch."""
import os
import sys

from stage2 import ROOT

sys.path.insert(0, str(ROOT / ".stage4-deps"))
import lightgbm

torch_site = os.environ.get("PM25_TORCH_SITE")
if torch_site:
    sys.path.insert(0, torch_site)
try:
    import torch
finally:
    if torch_site:
        sys.path.remove(torch_site)
