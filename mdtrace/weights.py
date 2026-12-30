"""Probe amplitudes and generalized DOS weights shared by DSF and VDOS."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from mdtrace.dsf.scattering import _scattering_length, coherent_scattering_lengths
from mdtrace.elements import TOTAL


def element_values(species, defaults, overrides, name):
    unknown = set(overrides).difference(species)
    if unknown:
        raise ValueError(f"unknown species in {name}: {sorted(unknown)}")
    table = {**defaults, **overrides}
    missing = set(species).difference(table)
    if missing:
        raise ValueError(f"supply {name} for {sorted(missing)}")
    values = np.array([table[label] for label in species], dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError(f"{name} must be finite and positive")
    return values


@lru_cache(maxsize=1)
def _form_factor_table():
    table = {}
    with Path(__file__).with_name("xray_f0.dat").open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#") or not line.strip():
                continue
            symbol, *coefficients = line.split()
            table[symbol] = np.asarray(coefficients, dtype=float)
    return table


def xray_factors(species, q):
    """Waasmaier–Kirfel neutral-atom amplitudes in electrons, shape (Q, species)."""
    q = np.atleast_1d(np.asarray(q, dtype=float))
    if q.ndim != 1 or not np.isfinite(q).all() or np.any((q < 0) | (q > 24 * np.pi)):
        raise ValueError("X-ray form factors require 0 <= Q <= 24 pi (1/Å)")
    # Isotopes share the same electronic form factor.
    names = ["H" if label in ("D", "T") else label.lstrip("0123456789") for label in species]
    table = _form_factor_table()
    missing = set(names).difference(table)
    if missing:
        raise ValueError(f"missing X-ray form factors for {sorted(missing)}")
    coeff = np.array([table[name] for name in names])
    s2 = (q[:, None, None] / (4 * np.pi)) ** 2
    return coeff[:, 5] + np.sum(coeff[:, :5] * np.exp(-s2 * coeff[:, 6:]), axis=-1)


def amplitudes(probe, species, q, lengths=None):
    """Use the full momentum transfer, including any reciprocal-lattice offset."""
    if probe == "xray":
        return xray_factors(species, q)
    if probe == "equal":
        return np.ones((len(q), len(species)))
    if probe != "neutron_coherent":
        raise ValueError(f"unknown coherent weighting {probe}")
    lengths = lengths or {}
    if set(lengths).difference(species):
        raise ValueError("neutron_lengths contains unknown species")
    b = np.array([complex(lengths[name]) if name in lengths else
                  _scattering_length(coherent_scattering_lengths, name, "coherent")
                  for name in species])
    if not np.isfinite(b).all():
        raise ValueError("neutron_lengths must be finite")
    if not b.imag.any():
        b = b.real
    return np.broadcast_to(b, (len(q), len(species)))


def xray_grid(params):
    """Either measured Q values with optional weights or a uniform interval."""
    points = params.vdos_xray_q
    weights = params.vdos_xray_weights
    bounds = params.vdos_xray_q_range
    step = params.vdos_xray_dq
    if bounds is not None:
        if points is not None or weights is not None or len(bounds) != 2:
            raise ValueError("specify vdos_xray_q_range with two endpoints or vdos_xray_q")
        low, high = bounds
        if not 0 <= low < high <= 24 * np.pi or step is None or not 0 < step <= high - low:
            raise ValueError("require a valid vdos_xray_q_range and positive vdos_xray_dq")
        # Midpoint quadrature also handles a shorter last interval.
        edges = np.arange(low, high, step)
        weights = np.diff(np.r_[edges[edges < high], high])
        points = edges[:len(weights)] + weights / 2
    elif points is None or not len(points) or step is not None:
        raise ValueError("specify vdos_xray_q or vdos_xray_q_range with vdos_xray_dq")
    if weights is None:
        weights = np.ones(len(points))
    weights = np.asarray(weights, dtype=float)
    if (len(weights) != len(points) or not np.isfinite(weights).all()
            or np.any(weights < 0) or weights.sum() <= 0):
        raise ValueError("provide one nonnegative weight per Q and a positive weight sum")
    return np.asarray(points), weights / weights.sum()


def dos_weights(species, masses, probe, *, cross_sections=None, q=None, q_weights=None):
    if probe == "intrinsic":
        return np.ones_like(masses)
    if probe == "neutron":
        sigma = element_values(species, TOTAL, cross_sections or {}, "cross_sections")
        return sigma / masses
    if probe == "xray" and q is not None:
        # Average squared form factors, since the input is a velocity power spectrum.
        return np.average(xray_factors(species, q)**2, axis=0, weights=q_weights) / masses
    raise ValueError("choose intrinsic, neutron or xray with explicit Q values")
