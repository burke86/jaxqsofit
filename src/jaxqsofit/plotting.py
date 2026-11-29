"""Compatibility alias for spectral plotting now owned by jaxsedfit."""

import sys

from jaxsedfit.plotting import spectral as _impl

sys.modules[__name__] = _impl
