"""Single-pass species amplitudes for coherent INS, IXS and number density."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

from mdtrace.dsf.gpu import GPUBackend
from mdtrace.dsf.partials import species_layout
from mdtrace.dsf.qpoints import build_qpoints
from mdtrace.dsf.results import calculation_configuration, source_signature, spectrum_units
from mdtrace.io import NetCDFReader, POSITIONS
from mdtrace.io.frames import SpectrumFrames
from mdtrace.parameters import get_density_weighting
from mdtrace.dsf.spectra import PLANCK_MEV_PS, _phase
from mdtrace.weights import amplitudes


def _workspace(shape):
    """Spill large complex arrays to a temporary mapping instead of rereading MD."""
    if np.prod(shape) * 16 <= 512 * 2**20:
        return np.empty(shape, dtype=np.complex128)
    with TemporaryFile() as scratch:
        return np.memmap(scratch, dtype=np.complex128, mode="w+", shape=shape)


def _cpu_density(frames, types, points, output, workers):
    order = np.argsort(types, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(types))[:-1]]
    # Each thread owns one Q column. Limit the number of concurrent phase arrays.
    per_thread = frames.batch * frames.atoms * 24
    workers = min(workers, len(points), max(1, 512 * 2**20 // per_thread))
    with ThreadPoolExecutor(workers) as pool:
        for rows, positions in frames:
            ordered = np.ascontiguousarray(positions[:, order], dtype=np.float64)

            def density(index):
                phase = _phase(ordered, points[index])
                output[rows, :, index] = np.add.reduceat(phase, offsets, axis=1)

            for _ in pool.map(density, range(len(points))):
                pass


def _gpu_density(frames, types, hkl, output, cp):
    source = Path(__file__).with_name("element_amplitude.cu").read_text(encoding="utf-8")
    kernel = cp.RawKernel(source, "element_amplitude")
    order = cp.asarray(np.argsort(types, kind="stable"))
    offsets = cp.asarray(np.r_[0, np.cumsum(np.bincount(types))], dtype=cp.int32)
    inverse = cp.asarray(np.linalg.inv(frames.cell))
    nodes = cp.ascontiguousarray(cp.asarray(hkl), dtype=cp.int32)
    for rows, positions in frames:
        # Integer reciprocal coordinates make wrapped and unwrapped atoms equivalent.
        fractional = cp.asarray(positions, dtype=cp.float64) @ inverse
        xyz = cp.ascontiguousarray((fractional[:, order] % 1).transpose(0, 2, 1))
        batch = cp.empty((len(positions), len(offsets) - 1, len(nodes)), dtype=cp.complex128)
        kernel((len(nodes), len(positions), len(offsets) - 1), (256,),
               (xyz, offsets, nodes, np.int32(frames.atoms), np.int32(len(nodes)), batch))
        batch.get(out=output[rows])


def _representatives(sampling):
    """Both spherical samplers return complete ±Q pairs with equal multiplicity."""
    hkl = np.rint(sampling["q_box"]).astype(np.int64)
    if sampling["q_mode"] != "spherical":
        return np.arange(len(hkl))
    # Use the sign of the first nonzero index, independently of the point order.
    first = np.argmax(hkl != 0, axis=1)
    return np.flatnonzero(hkl[np.arange(len(hkl)), first] > 0)


def _transforms(signal, plan, elastic, xp):
    """Transform all species together, keeping the complex phase for interference."""
    taper = xp.asarray(plan.taper)[:, None, None]
    signal = xp.asarray(signal)
    if elastic != "keep":
        # Work relative to a fixed frame to reduce cancellation near Bragg peaks.
        signal = signal - signal[0]
        if elastic == "trajectory":
            signal -= signal.mean(axis=0)
    for start in plan.starts:
        part = signal[start:start + plan.length]
        if elastic == "segment":
            part = part - part.mean(axis=0)
        yield xp.fft.fft(part * taper, axis=0)


def _intensity(transform, weights, powder, xp):
    # Contract before squaring. Species cross terms can have either sign.
    total = xp.einsum("tsq,qs->qt", transform, weights)
    power = abs(total)**2
    if powder:
        # F(-Q,f) = conj(F(Q,-f)). Conjugate the weights for complex b.
        partner = power
        if xp.iscomplexobj(weights):
            partner = abs(xp.einsum("tsq,qs->qt", transform, weights.conj()))**2
        reverse = (-xp.arange(power.shape[-1])) % power.shape[-1]
        power = 0.5 * (power + partner[:, reverse])
    return xp.fft.fftshift(power, axes=-1)


def _accumulate(frames, sampling, indices, signals, factors, pairs, elastic, params, xp):
    plan = frames.plan
    nodes = len(indices)
    powder = sampling["q_mode"] == "spherical"
    targets = sampling["q_group"][indices]
    weights = sampling.get("q_weights", np.ones(len(sampling["q_cart"])))[indices]
    weights = weights / np.bincount(targets, weights=weights)[targets]
    # With an unscaled FFT the two-sided density per THz integrates to <|rho|²>/N.
    scale = plan.dt / (frames.atoms * plan.power)
    if getattr(params, "spectrum_unit", "thz") == "mev":
        scale /= PLANCK_MEV_PS
    keep_windows = getattr(params, "dsf_output_sem", False) and plan.hop == plan.length
    shape = (plan.count if keep_windows else 1, len(sampling["q_axis"]), plan.length)
    sums = {name: np.zeros(shape) for name in factors}
    raw = _workspace((nodes, len(pairs), plan.length)) if len(pairs) else None
    # Bound the signal and FFT workspace even for a dense spherical mesh.
    per_q = 16 * (3 * plan.used * signals.shape[1] + plan.length * (len(pairs) + 6))
    chunk = max(1, 256 * 2**20 // per_q)
    for first in range(0, nodes, chunk):
        block = slice(first, min(first + chunk, nodes))
        local = {name: xp.asarray(values[block]) for name, values in factors.items()}
        partial = xp.zeros((len(targets[block]), len(pairs), plan.length), dtype=xp.complex128)
        windows = _transforms(signals[:, :, block], plan, elastic, xp)
        for window, transform in enumerate(windows):
            for name, factors_q in local.items():
                values = _intensity(transform, factors_q, powder, xp)
                if xp is not np:
                    values = xp.asnumpy(values)
                # Weight at the exact |Q| before collapsing the sample into shells.
                dest = sums[name][window if keep_windows else 0]
                np.add.at(dest, targets[block], values * weights[block, None])
            for k, (i, j) in enumerate(pairs):
                partial[:, k] += (transform[:, i] * transform[:, j].conj()).T
        if raw is not None:
            partial = xp.fft.fftshift(partial, axes=-1) * (scale / plan.count)
            raw[block] = partial if xp is np else xp.asnumpy(partial)
    maps = {name: values.sum(axis=0) * (scale / plan.count) for name, values in sums.items()}
    errors = {}
    if keep_windows and plan.count > 1:
        for name, values in sums.items():
            errors[name] = values.std(axis=0, ddof=1) * scale / np.sqrt(plan.count)
    return maps, errors, raw


def compute_coherent(params):
    """Share density amplitudes across all requested coherent probes."""
    probes = get_density_weighting(params).split()
    elastic = getattr(params, "dsf_elastic", None)
    if elastic is None:
        elastic = "segment" if getattr(params, "dsf_subtract_mean", False) else "keep"
    device = GPUBackend() if getattr(params, "device", "cpu") == "gpu" else nullcontext()
    with NetCDFReader(params.trajectory_path) as reader, device as gpu:
        frames = SpectrumFrames(reader, params, POSITIONS)
        plan = frames.plan
        sampling = build_qpoints(params, frames.cell)
        indices = _representatives(sampling)
        species, types, pairs = species_layout(frames.labels)
        # Use the integer box indices for both devices even if the supplied cell
        # or path vertices were rounded within the commensurability tolerance.
        hkl = np.rint(sampling["q_box"][indices])
        points = hkl @ (2 * np.pi * np.linalg.inv(frames.cell).T)
        sampling["q_cart"][indices] = points
        q = np.linalg.norm(points, axis=1)
        lengths = getattr(params, "neutron_lengths", {})
        factors = {p: amplitudes(p, species, q, lengths) for p in probes}
        signals = _workspace((plan.used, len(species), len(points)))
        if gpu is None:
            _cpu_density(frames, types, points, signals, getattr(params, "max_cores", 1))
        else:
            _gpu_density(frames, types, hkl, signals, gpu.cp)
        if not getattr(params, "dsf_partials", False):
            pairs = pairs[:0]
        maps, errors, raw = _accumulate(frames, sampling, indices, signals, factors, pairs,
                                        elastic, params, gpu.cp if gpu is not None else np)
        cropped = reader.info.n_frames - plan.used

    axis = "energy_mev" if getattr(params, "spectrum_unit", "thz") == "mev" else "frequency_thz"
    frequency = np.fft.fftshift(np.fft.fftfreq(plan.length, plan.dt))
    primary = probes[0]
    meta = dict(configuration=calculation_configuration(params), source_signature=source_signature(params),
                n_atoms=frames.atoms, frames_used=plan.used, frames_cropped=cropped, dt_ps=plan.dt,
                num_blocks=plan.count, block_size=plan.length, hop=plan.hop, window=plan.window,
                elastic=elastic, subtract_mean=elastic != "keep", normalization="density",
                q_mode=sampling["q_mode"], q_axis_label=sampling["q_axis_label"],
                q_path_labels=sampling["q_path_labels"], species_labels=species.tolist(),
                pair_indices=pairs.tolist(), spectral_density_axis=axis, sem_estimated=bool(errors),
                currents=False, experiment="number" if primary == "equal" else primary, density_weighting=primary,
                **spectrum_units(primary, "density", axis))
    if "neutron_coherent" in factors:
        meta["neutron_lengths"] = [str(b) for b in factors["neutron_coherent"][0]]
    result = dict(sampling, metadata=meta, freq_thz=frequency, energy_mev=frequency * PLANCK_MEV_PS,
                  sqw=maps[primary], coherent_sqw=maps[primary], probe_spectra=maps, probe_sem=errors,
                  representatives=indices, pair_density=raw, probe_weights=factors)
    return result
