"""Compatibility alias for shared spectral reparameterizations."""

import sys

from jaxsedfit.spectral import reparameterization as _impl

sys.modules[__name__] = _impl
