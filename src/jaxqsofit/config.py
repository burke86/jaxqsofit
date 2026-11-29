"""Compatibility alias for configuration now owned by :mod:`jaxsedfit`."""

import sys

from jaxsedfit.spectral import config as _impl

sys.modules[__name__] = _impl
