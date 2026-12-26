"""rayoptix: CPU-only 2D spectral geometric optics, chromatic dispersion and caustics."""

from rayoptix.physics import (
    abbe_number,
    critical_angle,
    fresnel_reflectance,
    power_report,
    refractive_index,
    snell_angle,
    trace_source,
)
from rayoptix.presets import get_preset, list_presets

__all__ = [
    "abbe_number",
    "critical_angle",
    "fresnel_reflectance",
    "get_preset",
    "list_presets",
    "power_report",
    "refractive_index",
    "snell_angle",
    "trace_source",
]

__version__ = "1.0.0"
