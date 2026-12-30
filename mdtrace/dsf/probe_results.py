"""Write coherent maps and reconstruct them from unweighted element pairs."""

import argparse
import json
from pathlib import Path

import numpy as np

from mdtrace.dsf.results import save_spectrum, spectrum_units
from mdtrace.weights import amplitudes


def map_prefixes(params):
    from mdtrace.parameters import get_density_weighting

    probes = get_density_weighting(params).split()
    prefix = str(getattr(params, "out_files_name", "mdtrace"))
    return {p: f"{prefix}_{p}" if len(probes) > 1 else prefix for p in probes}


def _save_pairs(result, prefix):
    """Keep one unweighted matrix per sampled direction for all probes."""
    index = result["representatives"]
    axes = ("q_axis", "q_counts", "q_available_counts", "q_path_ticks",
            "q_shell_intervals", "freq_thz", "energy_mev")
    arrays = {name: result[name] for name in axes}
    for name in ("q_cart", "q_box", "q_group"):
        arrays[name] = result[name][index]
    arrays["q_weights"] = result.get("q_weights", np.ones(len(result["q_cart"])))[index]
    # Separate NPY storage allows bounded, read-only access to large powder data.
    np.save(prefix + "_partials.npy", result["pair_density"])
    np.savez(prefix + "_partials.npz", metadata=json.dumps(result["metadata"]), **arrays)


def save_maps(result, params):
    prefixes = map_prefixes(params)
    prefix = str(params.out_files_name)
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    if result["pair_density"] is not None:
        _save_pairs(result, prefix)
    sem = getattr(params, "dsf_output_sem", False)
    for name, path in prefixes.items():
        values = result["probe_spectra"][name]
        meta = result["metadata"].copy()
        meta.update(density_weighting=name, experiment="number" if name == "equal" else name,
                    **spectrum_units(name, "density", meta["spectral_density_axis"]))
        output = dict(result, metadata=meta, sqw=values, coherent_sqw=values)
        if sem:
            output["sqw_sem"] = result["probe_sem"][name] if result["probe_sem"] else np.full_like(values, np.nan)
        save_spectrum(output, path, sem=sem)


def combine_pairs(pairs, indices, factors, groups, weights, *, powder, components=False):
    """Reduce raw C_ij(Q,E) to signed contributions on the requested Q grid."""
    nodes, channels, bins = pairs.shape
    size = int(groups.max()) + 1
    total = np.zeros((size, bins))
    parts = np.zeros((channels, size, bins)) if components else None
    weights = weights / np.bincount(groups, weights=weights)[groups]
    # The shifted zero bin is at floor(L/2) for both odd and even lengths.
    reverse = (2 * (bins // 2) - np.arange(bins)) % bins
    chunk = max(1, 32 * 2**20 // (bins * pairs.dtype.itemsize))
    for start in range(0, nodes, chunk):
        block = slice(start, start + chunk)
        for channel, (i, j) in enumerate(indices):
            cross = pairs[block, channel]
            if powder:
                # Conjugate the opposite-Q cross spectrum before applying complex b.
                cross = (cross + cross[:, reverse].conj()) / 2
            coefficient = factors[block, i] * factors[block, j].conj()
            term = (cross * coefficient[:, None]).real
            if i != j:
                term *= 2
            term *= weights[block, None]
            np.add.at(total, groups[block], term)
            if components:
                np.add.at(parts[channel], groups[block], term)
    return total, parts


def reweight_maps(prefix, probe, *, lengths=None, components=False):
    """Load the shared compact archive, without reading positions or velocities."""
    with np.load(str(prefix) + "_partials.npz") as data:
        result = dict(data)
    meta = json.loads(str(result.pop("metadata")))
    pairs = np.load(str(prefix) + "_partials.npy", mmap_mode="r")
    species = meta["species_labels"]
    q = np.linalg.norm(result["q_cart"], axis=1)
    if lengths is None:
        lengths = meta["configuration"].get("neutron_lengths", {})
    factors = amplitudes(probe, species, q, lengths)
    if probe == "neutron_coherent":
        meta["neutron_lengths"] = [str(b) for b in factors[0]]
    indices = meta["pair_indices"]
    if pairs.shape != (len(q), len(indices), len(result["freq_thz"])):
        raise ValueError("partial spectra and their Q/energy metadata disagree")
    total, parts = combine_pairs(pairs, indices, factors, result["q_group"], result["q_weights"],
                                 powder=meta["q_mode"] == "spherical", components=components)
    meta.update(density_weighting=probe, experiment="number" if probe == "equal" else probe,
                postprocessing=["reweight_maps"], sem_estimated=False,
                **spectrum_units(probe, "density", meta["spectral_density_axis"]))
    result.update(metadata=meta, sqw=total, coherent_sqw=total, contributions=parts)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", help="shared prefix of the two partial files")
    parser.add_argument("--output", required=True)
    parser.add_argument("--density-weighting", required=True, choices=("equal", "neutron_coherent", "xray"))
    parser.add_argument("--components", action="store_true")
    parser.add_argument("--lengths", nargs="+", help="coherent length overrides in fm, e.g. B 5.30")
    args = parser.parse_args()
    lengths = None
    if args.lengths:
        from mdtrace.parameters import read_overrides
        if args.density_weighting != "neutron_coherent":
            parser.error("--lengths requires neutron_coherent")
        lengths = read_overrides(args.lengths)
    result = reweight_maps(args.prefix, args.density_weighting, lengths=lengths, components=args.components)
    if Path(args.output + ".dsf").exists():
        parser.error("choose a new output prefix")
    save_spectrum(result, args.output)
    if args.components:
        meta = result["metadata"]
        np.savez(args.output + "_components.npz", species=meta["species_labels"],
                 pair_indices=meta["pair_indices"], contributions=result["contributions"],
                 q_axis=result["q_axis"], energy=result["energy_mev"], spectrum=result["sqw"])


if __name__ == "__main__":
    main()
