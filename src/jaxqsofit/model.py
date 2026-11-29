"""Compatibility alias for the spectral model now owned by jaxsedfit."""

import sys

from jaxsedfit.spectral import model as _impl

sys.modules[__name__] = _impl
