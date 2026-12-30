"""Mass-weighted velocity periodograms, following the MD-NS mode convention."""

from contextlib import nullcontext

import numpy as np

from mdtrace.dsf.commensurate import BZPathHelper
from mdtrace.dsf.gpu import GPUBackend
from mdtrace.dsf.spectra import PLANCK_MEV_PS
from mdtrace.elements import MASS
from mdtrace.io import NetCDFReader, VELOCITIES
from mdtrace.io.frames import SpectrumFrames
from mdtrace.weights import element_values, xray_grid
from mdtrace.vdos.results import reweight_vdos


def _velocity_windows(frames, atom_mass, remove_com, xp):
    """Keep the overlapping tail in memory and read each velocity frame once."""
    plan = frames.plan
    buffer = xp.empty((plan.length, frames.atoms, 3), dtype=xp.float64)
    filled = 0
    for _, batch in frames:
        velocity = xp.asarray(batch, dtype=xp.float64) / 100.0  # m/s to Å/ps
        if remove_com:
            center = xp.einsum("tij,i->tj", velocity, atom_mass) / atom_mass.sum()
            velocity -= center[:, None, :]
        while len(velocity):
            take = min(plan.length - filled, len(velocity))
            buffer[filled:filled + take] = velocity[:take]
            filled += take
            velocity = velocity[take:]
            if filled == plan.length:
                yield buffer
                filled -= plan.hop
                if filled:
                    # The slices overlap when the hop is shorter than half a segment.
                    tail = buffer[plan.hop:]
                    buffer[:filled] = tail.copy() if filled > plan.hop else tail


def _velocity_power(frames, types, masses, remove_com, xp):
    plan = frames.plan
    taper = xp.asarray(plan.taper)
    atom_mass = xp.asarray(masses[types])
    groups = [xp.asarray(np.flatnonzero(types == i)) for i in range(len(masses))]
    power = xp.zeros((len(groups), plan.length // 2 + 1), dtype=xp.float64)
    # Bound the FFT work array separately from the rolling velocity buffer.
    tile = max(1, (64 * 2**20) // (plan.length * 3 * 8))
    for velocity in _velocity_windows(frames, atom_mass, remove_com, xp):
        for i, group in enumerate(groups):
            for first in range(0, len(group), tile):
                atoms = group[first:first + tile]
                signal = velocity[:, atoms, :].transpose(1, 2, 0) * taper
                transform = xp.fft.rfft(signal, axis=-1)
                power[i] += (abs(transform)**2).sum(axis=(0, 1))
    # DC and the even-length Nyquist bin have no negative-frequency partner.
    power[:, 1:(plan.length + 1) // 2] *= 2
    if xp is not np:
        power = xp.asnumpy(power)
    return masses[:, None] * power


def compute_vdos(params):
    device = GPUBackend() if params.device == "gpu" else nullcontext()
    with NetCDFReader(params.trajectory_path) as trajectory, device as gpu:
        frames = SpectrumFrames(trajectory, params, VELOCITIES)
        plan = frames.plan
        species, types = np.unique(frames.labels, return_inverse=True)
        masses = element_values(species, MASS, params.masses, "masses")
        modes = 3
        if params.vdos_normalization == "primitive":
            transform = BZPathHelper(params.prim_unitcell, frames.cell).P
            copies = abs(round(np.linalg.det(transform)))
            if np.any(np.bincount(types) % copies):
                raise ValueError("species counts are incompatible with prim_unitcell")
            modes = 3 * (frames.atoms // copies)
        power = _velocity_power(frames, types, masses, params.vdos_remove_com,
                                gpu.cp if gpu is not None else np)
    if not np.isfinite(power).all() or power.sum() <= 0:
        raise ValueError("VDOS requires finite, nonzero velocity fluctuations")

    frequency = np.fft.rfftfreq(plan.length, plan.dt)
    spacing = plan.df * (PLANCK_MEV_PS if params.spectrum_unit == "mev" else 1.0)
    # Normalize once for all species to preserve the relative kinetic energies.
    partial = power * (modes / (power.sum() * spacing))
    result = dict(species=species, masses=masses, counts=np.bincount(types),
                  frequency=frequency, energy=frequency * PLANCK_MEV_PS,
                  partial=partial, spacing=spacing, modes=modes, unit=params.spectrum_unit,
                  normalization=params.vdos_normalization, frames=plan.used, windows=plan.count,
                  segment=plan.length, hop=plan.hop, window=plan.window, dt_ps=plan.dt,
                  remove_com=params.vdos_remove_com)
    probes = params.vdos_weighting.split()
    q, weights = xray_grid(params) if "xray" in probes else (None, None)
    return reweight_vdos(result, probes, cross_sections=params.cross_sections, q=q, q_weights=weights)
