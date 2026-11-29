"""Compatibility alias for custom spectral components."""

import sys

from jaxsedfit.spectral import custom_components as _impl

sys.modules[__name__] = _impl
