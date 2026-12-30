"""Portable VDOS output and trajectory-independent weighting."""

import json
from pathlib import Path

import numpy as np

from mdtrace.dsf.results import source_signature
from mdtrace.weights import dos_weights


def reweight_vdos(data, probes, *, cross_sections=None, q=None, q_weights=None):
    """Apply a single scale per probe to retain additive elemental contributions."""
    if isinstance(probes, str):
        probes = probes.split()
    # Drop earlier weighted arrays before exporting a different probe selection.
    prior = set()
    for probe in data.get("probes", []):
        prior.update((probe, probe + "_partial", probe + "_weights"))
    prior.update(("q", "q_weights", "signature"))
    result = {k: v for k, v in data.items() if k not in prior}
    result["probes"] = np.asarray(probes)
    if "xray" in probes:
        if q is None:
            q, q_weights = data.get("q"), data.get("q_weights")
        if q is None:
            raise ValueError("X-ray VDOS requires momentum transfers in 1/Å")
        q = np.atleast_1d(q)
        weights = np.asarray(q_weights) if q_weights is not None else np.ones(len(q))
        if (q.shape != weights.shape or not np.isfinite(weights).all()
                or np.any(weights < 0) or weights.sum() <= 0):
            raise ValueError("invalid Q weights")
        result.update(q=q, q_weights=weights / weights.sum())
    for probe in probes:
        if probe == "neutron" and cross_sections is None and "neutron_weights" in data:
            factors = data["neutron_weights"]
        else:
            factors = dos_weights(data["species"], data["masses"], probe,
                                  cross_sections=cross_sections, q=q, q_weights=q_weights)
        weighted = factors[:, None] * data["partial"]
        weighted *= data["modes"] / (weighted.sum() * data["spacing"])
        result[probe + "_weights"] = factors
        result[probe + "_partial"] = weighted
        result[probe] = weighted.sum(axis=0)
    return result


def signature(params):
    from mdtrace.parameters import vdos_params
    keys = set(vdos_params) | {"prim_unitcell", "time_step", "output_data_stride", "num_blocks",
                               "spectrum_segment", "spectrum_hop", "spectrum_unit", "spectrum_window",
                               "lammps_unit"}
    settings = {key: getattr(params, key) for key in keys - {"if_show_figures"}}
    return json.dumps([source_signature(params), settings], sort_keys=True, default=lambda a: a.tolist())


def ready(params):
    prefix = params.out_files_name
    try:
        with np.load(prefix + ".npz") as data:
            if data["signature"] != signature(params):
                return False
        outputs = [prefix + ".dat"]
        if params.vdos_partials:
            outputs.append(prefix + "_partial.dat")
        return all(Path(path).stat().st_size > 0 for path in outputs)
    except (OSError, ValueError, KeyError, EOFError):
        return False


def save_vdos(result, params):
    prefix = str(params.out_files_name)
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    axes = [result["energy"], result["frequency"]]
    probes = list(result["probes"])
    unit = "meV" if result["unit"] == "mev" else "THz"
    header = f"modes per {result['normalization']} per {unit}\nE_meV THz "
    np.savetxt(prefix + ".dat", np.column_stack(axes + [result[p] for p in probes]),
               header=header + " ".join(probes))
    if params.vdos_partials:
        names = [f"{p}_{s}" for p in probes for s in result["species"]]
        columns = [result[p + "_partial"].T for p in probes]
        np.savetxt(prefix + "_partial.dat", np.column_stack(axes + columns),
                   header=header + " ".join(names))
    # The small archive keeps intrinsic partials even for a weighted-only run.
    stamp = signature(params) if hasattr(params, "trajectory_file") else "reweighted"
    np.savez(prefix + ".npz", **result, signature=stamp)


def main():
    import argparse
    from types import SimpleNamespace

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="VDOS .npz archive")
    parser.add_argument("--output", required=True, help="new output prefix")
    parser.add_argument("--probes", nargs="+", choices=("intrinsic", "neutron", "xray"), required=True)
    parser.add_argument("--q", type=float, nargs="+", help="momentum transfers in 1/Å")
    parser.add_argument("--weights", type=float, nargs="+", help="relative weights of the supplied Q points")
    args = parser.parse_args()
    if args.weights is not None and args.q is None:
        parser.error("--weights requires --q")
    if any(Path(args.output + ext).exists() for ext in (".npz", ".dat", "_partial.dat")):
        parser.error("choose a new output prefix")
    with np.load(args.source) as archive:
        result = reweight_vdos(dict(archive), args.probes, q=args.q, q_weights=args.weights)
    save_vdos(result, SimpleNamespace(out_files_name=args.output, vdos_partials=True))


if __name__ == "__main__":
    main()
