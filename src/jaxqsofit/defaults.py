"""Compatibility alias for spectral defaults now owned by jaxsedfit."""

import sys

from jaxsedfit.spectral import defaults as _impl

sys.modules[__name__] = _impl
