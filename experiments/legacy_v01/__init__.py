"""Frozen copy of the ats-smote 0.1.0 sampler (git tag ``v0.1.0``).

Kept unchanged so the v0.1 experiments stay reproducible and so v0.2 can be
compared with v0.1 on identical inputs. Do not use it for new work.
"""

from .sampler import AdaptiveTangentSpaceSMOTE, SamplingError

__all__ = ["AdaptiveTangentSpaceSMOTE", "SamplingError"]
