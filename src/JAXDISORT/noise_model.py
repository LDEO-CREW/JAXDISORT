"""Measurement-error models of the top-of-atmosphere reflectances (`docs/RETRIEVAL.md`, section Error model).

The observable is the bidirectional reflectance ``rho = pi u / (mu0 I0)``, stacked band-major over
``(n_bands, n_view)``. A `NoiseModel` gives the assumed error covariance ``Se``, which weights the retrieval and sets
every information-content number, and draws error realizations for noisy synthetic measurements (`NoiseModel.sample`).

The relative error of the measurement in band ``b`` at view ``v`` is a sum of independent zero-mean terms::

    e_rand[b, v]    independent for every measurement
    e_band[b]       band calibration, shared by all views of band b
    e_view[v]       view (camera) calibration, shared by all bands of view v
    e_all           absolute scale, shared by every measurement

plus an additive floor, so

    Se = diag((k_rand rho)^2 + floor^2) + rho rho^T o (k_band^2 [same band] + k_view^2 [same view] + k_all^2).

A calibration error does not average down over views: with it shared by a band's views, repeating a view gains
nothing, and what distinct views add is the angular pattern.
"""
from dataclasses import dataclass

import numpy as np


def band_major_layout(n, n_bands):
    """Band and view index of each element of a band-major ``(n_bands, n_view)`` vector."""
    n_view, rem = divmod(int(n), int(n_bands))
    if rem:
        raise ValueError(f"observation length {n} is not a multiple of n_bands={n_bands}")
    return np.repeat(np.arange(n_bands), n_view), np.tile(np.arange(n_view), n_bands)


@dataclass(frozen=True)
class NoiseModel:
    """Reflectance-error model (see the module docstring).

    Parameters
    ----------
    k_rand : relative error independent between measurements (e.g. 0.005 = 0.5 %).
    floor : additive reflectance floor, independent between measurements.
    k_band : relative calibration error shared by all views of a band.
    k_view : relative calibration error shared by all bands of a view.
    k_all : relative error shared by every measurement.
    name : label for provenance / plotting.

    All coefficients are scalars, the same for every band and view.
    """

    k_rand: float
    floor: float = 0.0
    k_band: float = 0.0
    k_view: float = 0.0
    k_all: float = 0.0
    name: str = "custom"

    @property
    def correlated(self):
        """True if any term is shared between measurements (``Se`` is then not diagonal)."""
        return bool(self.k_band or self.k_view or self.k_all)

    def sigma(self, rho):
        """Per-observation 1σ error (the square root of the diagonal of ``Se``)."""
        rho = np.abs(np.asarray(rho, float)).ravel()
        k2 = self.k_rand ** 2 + self.k_band ** 2 + self.k_view ** 2 + self.k_all ** 2
        return np.sqrt(k2 * rho ** 2 + self.floor ** 2)

    def sigma_independent(self, rho):
        """1σ of the part of the error that is independent between measurements. An error
        that differs from view to view (a truncated Fourier series, a forward-model
        tolerance) has to be small against this, not against :meth:`sigma`: the shared
        calibration terms forgive only a factor common to a band or a view."""
        rho = np.abs(np.asarray(rho, float)).ravel()
        return np.sqrt((self.k_rand * rho) ** 2 + self.floor ** 2)

    def cov(self, rho, band, view):
        """Error covariance for measurements with explicit ``band`` / ``view`` labels.

        Labels may repeat: two entries with the same band and view are two readings
        of one detector, sharing its calibration and nothing else. This is what
        makes a matched-count control ("one view measured n times") expressible.
        """
        rho = np.asarray(rho, float).ravel()
        band, view = np.asarray(band), np.asarray(view)
        S = np.diag((self.k_rand * rho) ** 2 + self.floor ** 2)
        if self.correlated:
            shared = (self.k_band ** 2 * (band[:, None] == band[None, :])
                      + self.k_view ** 2 * (view[:, None] == view[None, :])
                      + self.k_all ** 2)
            S = S + np.outer(rho, rho) * shared
        return S

    def Se(self, rho, n_bands=None):
        """Assumed measurement-error covariance (what the retrieval inverts).

        ``rho`` is band-major over ``(n_bands, n_view)``; ``n_bands`` is required
        when the model has a shared term.
        """
        rho = np.asarray(rho, float).ravel()
        if not self.correlated:
            return np.diag(self.sigma(rho) ** 2)
        if n_bands is None:
            raise ValueError("a model with shared calibration terms needs n_bands "
                             "(the observation is band-major over (n_bands, n_view))")
        return self.cov(rho, *band_major_layout(rho.size, n_bands))

    def sample(self, rho, seed=0, n_bands=None):
        """An error *realization* ``ρ (1 + e) + floor·n`` (for a noisy synthetic obs)."""
        rho = np.asarray(rho, float)
        flat = rho.ravel()
        rng = np.random.default_rng(seed)
        rel = self.k_rand * rng.standard_normal(flat.size)
        if self.correlated:
            if n_bands is None:
                raise ValueError("a model with shared calibration terms needs n_bands")
            band, view = band_major_layout(flat.size, n_bands)
            rel = (rel + self.k_band * rng.standard_normal(band.max() + 1)[band]
                   + self.k_view * rng.standard_normal(view.max() + 1)[view]
                   + self.k_all * rng.standard_normal())
        out = flat * (1.0 + rel) + self.floor * rng.standard_normal(flat.size)
        return out.reshape(rho.shape)


def independent(k_rand=0.02, floor=1e-3):
    """``k_rand`` relative error plus a floor, independent between all measurements (diagonal ``Se``). It treats
    calibration error as if it averaged down over views; prefer :func:`band_calibrated`."""
    return NoiseModel(k_rand=k_rand, floor=floor, name="independent")


def band_calibrated(k_band=0.02, k_rand=0.005, floor=1e-3):
    """Calibration-dominated error, the default (`docs/RETRIEVAL.md`, section Error model): ``k_band`` per band,
    shared by that band's views and independent between bands, plus ``k_rand`` independent error and a floor.
    ``k_band = 2 %`` is the scale of an absolute gain calibration; ``k_rand = 0.5 %`` that of the remaining radiometric
    error of a well-characterized imager. The full-system information depends mainly on ``k_rand``, the single-view
    baseline on ``k_band``.
    """
    return NoiseModel(k_rand=k_rand, floor=floor, k_band=k_band, name="band-calibrated")


def three_level(k_all=0.03, k_band=0.01, k_view=0.01, k_rand=0.005, floor=1e-3):
    """A multi-camera instrument: ``k_all`` common to every measurement, ``k_band`` per
    band, ``k_view`` per view (camera), ``k_rand`` independent. The defaults follow
    MISR's requirement at full signal (3 % absolute, 1 % band-relative, 1 %
    camera-relative; Bruegge et al. 2004). Used as a sensitivity case for the
    information content: the common term makes band ratios precise, which raises the
    single-view information.
    """
    return NoiseModel(k_rand=k_rand, floor=floor, k_band=k_band, k_view=k_view, k_all=k_all,
                      name="three-level")


_PRESETS = {"band": band_calibrated, "independent": independent, "three-level": three_level}


def from_spec(spec):
    """A model from ``"<preset>[:<number>...]"``: the preset name, then its leading
    positional arguments. ``"band"`` is :func:`band_calibrated` at its defaults,
    ``"band:0.03:0.005"`` sets ``k_band`` and ``k_rand``, ``"independent:0.02"`` is :func:`independent` with 2 %."""
    name, *args = str(spec).split(":")
    if name not in _PRESETS:
        raise ValueError(f"unknown noise model {name!r}; expected one of {sorted(_PRESETS)}")
    return _PRESETS[name](*map(float, args))
