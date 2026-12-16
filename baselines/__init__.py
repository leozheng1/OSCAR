"""SABR baseline algorithms evaluated in Section 3.1 of the OSCAR paper.

Included baselines:
- Mpc+fixed-preload (`mpc_fixed_preload.py`): Official MMGC2022 baseline
- PDAS (`pdas.py`): Probability-driven adaptive streaming (ACM MM 2022)
- DHP (`dhp.py`): Retention-aware dynamic heuristic prefetching (MMM 2023)
- DAM (`dam.py`): Deep RL with action masking (ACM MM 2022)
- Incendio (`incendio.py`): Multi-agent RL with expert guidance (NOSSDAV 2023)
"""

from .mpc_fixed_preload import Algorithm as MpcFixedPreloadAlgorithm
from .pdas import Algorithm as PDASAlgorithm
from .dhp import Algorithm as DHPAlgorithm

__all__ = [
    "MpcFixedPreloadAlgorithm",
    "PDASAlgorithm",
    "DHPAlgorithm",
]
