"""Compatibility alias for reusable spectral components."""

import sys

from jaxsedfit.spectral import components as _impl

sys.modules[__name__] = _impl
