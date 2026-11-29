"""Compatibility alias for shared spectral NUTS geometry."""

import sys

from jaxsedfit.spectral import geometry as _impl

sys.modules[__name__] = _impl
