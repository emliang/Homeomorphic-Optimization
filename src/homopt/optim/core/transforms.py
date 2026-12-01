"""Shared runtime mechanics for optimizers operating through a homeomorphism."""

from __future__ import annotations

from .tensors import _project_to_ball


class LatentBallProjectionMixin:
    """Project latent states through the active map's declared norm ball."""

    def project_to_ball(self, z):
        return _project_to_ball(z, self.hom_map.p_norm)


class HomMapRuntimeMixin(LatentBallProjectionMixin):
    """Call a configured homeomorphism without repeating signature branches."""

    def _hom_forward(self, z):
        if self._hom_forward_supports_method:
            return self._hom_forward_fn(z, method=self.hom_map_gradient)
        return self._hom_forward_fn(z)

    def _hom_forward_with_state(self, z):
        if self._hom_forward_supports_return_state:
            return self._hom_forward_fn(
                z,
                method=self.hom_map_gradient,
                return_state=True,
            )
        return self._hom_forward(z), None


__all__ = ["HomMapRuntimeMixin", "LatentBallProjectionMixin"]
