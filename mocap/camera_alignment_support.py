"""GeoCalib support over the pinned Flow runtime, for MAMMA and PromptHMR.

Upstream builds this overlay on its own after moving PEAR out. This fork keeps
PEAR, whose Camera Align installs the same GeoCalib overlay (see
``mocap/pear/alignment_support.py`` and ``tools/setup_pear_alignment.py``), so
every workflow uses that one installation.
"""
from .pear.alignment_support import activate, configuration

__all__ = ['activate', 'configuration']
