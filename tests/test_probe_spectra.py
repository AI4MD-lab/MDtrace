"""Small direct sums for the coherent maps and mass-weighted velocity spectra."""

from pathlib import Path

import numpy as np
import pytest

from mdtrace.dsf import compute_dsf, load_spectra, save_dsf
from mdtrace.dsf.postprocess import reweight_scattering
from mdtrace.dsf.probe_results import reweight_maps
from mdtrace.dsf.qpoints import average_q_groups, build_qpoints
from mdtrace.dsf.spectra import PLANCK_MEV_PS
from mdtrace.parser import read_input
from mdtrace.pipeline import run
from mdtrace.vdos.results import reweight_vdos
from mdtrace.vdos.vdos import compute_vdos
from mdtrace.weights import xray_factors
from tests.test_dsf_modes import _write


def _input(tmp_path, settings, length=9, device="cpu"):
    rng = np.random.default_rng(127)
    positions = rng.normal(size=(24, 8, 3))
    velocities = rng.normal(size=positions.shape)
    types = np.tile([0, 1], 4)
    # Change the atom order exactly at a batch boundary.
    ids = np.tile(np.arange(8), (24, 1))
    ids[5:15] = ids[5:15, ::-1]
    path = tmp_path / "sample.nc"
    _write(path, np.take_along_axis(positions, ids[..., None], axis=1),
           velocities=np.take_along_axis(velocities, ids[..., None], axis=1),
           cell=np.eye(3) * 4 * np.pi, types=types[ids], ids=ids)
    control = tmp_path / "input.in"
    control.write_text(f"""trajectory_file = sample.nc
action = compute
out_files_name = {tmp_path / 'maps'}
device = {device}
time_step = 2
output_data_stride = 5
atom_types = B As
prim_unitcell = 6.283185307179586 0 0 0 6.283185307179586 0 0 0 6.283185307179586
netcdf_batch_size = 5
spectrum_segment = {length}
spectrum_hop = 3
spectrum_window = hann
spectrum_unit = meV
{settings}
""", encoding="utf-8")
    params = read_input(control)
    params.trajectory_path = str(path)
    return params, positions, velocities


PROBES = """density_weighting = equal neutron_coherent xray
neutron_lengths = B 5.3-0.213j As 6.58
dsf_partials = 1
dsf_elastic = trajectory
"""
PATH = """dsf_q_mode = path
dsf_q_path = 0 0 0  1 0 0
dsf_q_offset = 1 0 0
"""
POWDER = """dsf_q_mode = spherical
dsf_q_max = 2.4
dsf_q_bin_width = 0.8
dsf_sampling = crystal
dsf_directions = 2
"""
VDOS = """method = vdos
vdos_weighting = intrinsic neutron xray
vdos_normalization = atom
vdos_partials = 1
vdos_xray_q = 2 6
vdos_xray_weights = 1 3
masses = B 10 As 75
cross_sections = B 5 As 6
"""


@pytest.mark.parametrize("length", [9, 10])
@pytest.mark.parametrize("geometry", [PATH, POWDER])
def test_maps_against_explicit_positive_and_negative_q(tmp_path, geometry, length):
    params, positions, _ = _input(tmp_path, PROBES + geometry, length)
    result = compute_dsf(params)
    save_dsf(result, params)
    q = result["q_cart"]
    if geometry == PATH:
        np.testing.assert_allclose(q[:, 0], [1, 1.5, 2])
    else:
        groups = result["q_group"]
        np.testing.assert_allclose(np.bincount(groups, weights=result["q_weights"]),
                                   result["q_available_counts"])
        parent = np.isclose(q, np.rint(q)).all(axis=1)
        assert parent.any() and np.all(result["q_weights"][parent] == 1)
        params.dsf_directions = 0
        full = build_qpoints(params, np.eye(3) * 4 * np.pi)
        all_parent = np.isclose(full["q_cart"], np.rint(full["q_cart"])).all(axis=1)
        assert parent.sum() == all_parent.sum()

    taper = np.hanning(length + 1)[:-1]
    starts = range(0, len(positions) - length + 1, 3)
    phase = np.exp(1j * (positions[:starts[-1] + length] @ q.T))
    probes = {"equal": np.ones((len(q), 2)), "neutron_coherent": np.tile(
              [5.3 - .213j, 6.58], (len(q), 1)),
              "xray": xray_factors(["B", "As"], np.linalg.norm(q, axis=1))}
    for name, factors in probes.items():
        # Sum atomic amplitudes directly, including both signs of Q for powder.
        density = (phase * np.tile(factors.T, (4, 1))).sum(axis=1)
        density -= density.mean(axis=0)
        powers = []
        for start in starts:
            signal = density[start:start + length] * taper[:, None]
            powers.append(abs(np.fft.fft(signal, axis=0))**2)
        expected = np.fft.fftshift(np.mean(powers, axis=0), axes=0).T
        expected *= .01 / (8 * (taper @ taper) * PLANCK_MEV_PS)
        expected = average_q_groups(expected, result)
        actual = load_spectra(params.out_files_name + "_" + name)
        np.testing.assert_allclose(actual["sqw"], expected, atol=1e-13)
        assert actual["metadata"]["density_weighting"] == name
        rebuilt = reweight_maps(params.out_files_name, name, components=True)
        np.testing.assert_allclose(rebuilt["sqw"], expected, atol=1e-13)
        np.testing.assert_allclose(rebuilt["contributions"].sum(axis=0), expected, atol=1e-13)


@pytest.mark.parametrize("length", [9, 10])
def test_vdos_velocity_fft_and_integral(tmp_path, length):
    params, _, velocity = _input(tmp_path, VDOS, length)
    run(params)
    with np.load(params.out_files_name + ".npz") as archive:
        data = dict(archive)
    masses = np.tile([10, 75], 4)
    velocity -= np.average(velocity, axis=1, weights=masses)[:, None]
    # Fold an independent, two-sided FFT onto |f|, counting Nyquist once.
    bins = np.abs(np.rint(np.fft.fftfreq(length) * length)).astype(int)
    power = np.zeros((2, length // 2 + 1))
    for start in range(0, len(velocity) - length + 1, 3):
        taper = np.hanning(length + 1)[:-1]
        block = velocity[start:start + length] * taper[:, None, None]
        energy = abs(np.fft.fft(block, axis=0))**2 * masses[None, :, None]
        for index, offset in enumerate([1, 0]):  # Alphabetic order: As, B
            np.add.at(power[index], bins, energy[:, offset::2].sum(axis=(1, 2)))
    np.testing.assert_allclose(data["partial"], power * 3 / (power.sum() * data["spacing"]))
    np.testing.assert_allclose(data["neutron_weights"], [6/75, 5/10])
    factors = xray_factors(["As", "B"], np.array([2., 6.]))
    np.testing.assert_allclose(data["xray_weights"], (factors[0]**2 + 3*factors[1]**2) / (4 * np.array([75, 10])))
    for name in data["probes"]:
        np.testing.assert_allclose(data[name].sum() * data["spacing"], 3)
        np.testing.assert_allclose(data[name + "_partial"].sum(axis=0), data[name])
    offline = reweight_vdos(data, ["xray"], q=[4.])
    assert not np.allclose(offline["xray"], data["xray"])


def test_block_archive_supports_q_dependent_weights(tmp_path):
    params, _, _ = _input(tmp_path, PROBES + PATH)
    params.spectrum_segment = params.spectrum_hop = params.dsf_elastic = None
    params.spectrum_window = "boxcar"
    params.num_blocks = 2
    params.neutron_lengths = {}
    params.density_weighting = "equal"
    original = compute_dsf(params)
    weighted = reweight_scattering(original, density_weighting="xray")
    params.density_weighting = "xray"
    direct = compute_dsf(params)
    np.testing.assert_allclose(weighted["sqw"], direct["sqw"], atol=1e-13)


def test_missing_ixs_momentum_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="vdos_xray_q"):
        _input(tmp_path, "method = vdos\nvdos_weighting = xray")


def test_primitive_mode_count_and_xray_interval(tmp_path):
    params, _, _ = _input(tmp_path, """method = vdos
vdos_weighting = intrinsic xray
vdos_xray_q_range = 2 7
vdos_xray_dq = 2
""")
    # Four copies of a two-atom cell in a 2 x 2 x 1 supercell.
    params.prim_unitcell[2, 2] *= 2
    data = compute_vdos(params)
    assert data["normalization"] == "primitive"
    np.testing.assert_allclose(data["q"], [3, 5, 6.5])
    np.testing.assert_allclose(data["q_weights"], [.4, .4, .2])
    for name in data["probes"]:
        np.testing.assert_allclose(data[name].sum() * data["spacing"], 6)


def test_rounded_primitive_preserves_powder_reflections(tmp_path):
    params, _, _ = _input(tmp_path, PROBES + POWDER)
    cell = np.eye(3) * 4 * np.pi
    expected = build_qpoints(params, cell)
    params.prim_unitcell *= 1.00001
    sampled = build_qpoints(params, cell)
    np.testing.assert_allclose(sampled["q_cart"], expected["q_cart"])
    np.testing.assert_allclose(sampled["q_weights"], expected["q_weights"])


@pytest.mark.parametrize("elastic", ["keep", "segment", "trajectory"])
def test_density_sum_rule_and_block_errors(tmp_path, elastic):
    params, positions, _ = _input(tmp_path, PATH + f"dsf_elastic = {elastic}", length=8)
    params.spectrum_window = "boxcar"
    params.spectrum_hop = 8
    params.dsf_output_sem = True
    params.spectrum_unit = "thz"
    data = compute_dsf(params)
    density = np.exp(1j * (positions @ data["q_cart"].T)).sum(axis=1).reshape(3, 8, -1)
    if elastic == "segment":
        density -= density.mean(axis=1, keepdims=True)
    elif elastic == "trajectory":
        density -= density.mean(axis=(0, 1))
    # Parseval's identity fixes the absolute normalization, independently of the FFT.
    df = np.diff(data["freq_thz"])[0]
    expected = np.mean(abs(density)**2, axis=(0, 1)) / positions.shape[1]
    np.testing.assert_allclose(data["sqw"].sum(axis=1) * df, expected)
    dc = abs(density.mean(axis=1))**2 / (positions.shape[1] * df)
    np.testing.assert_allclose(data["probe_sem"]["equal"][:, 4], dc.std(axis=0, ddof=1) / np.sqrt(3),
                               atol=1e-15)


def test_offline_cli_writes_reloadable_maps(tmp_path, monkeypatch):
    from mdtrace.dsf.probe_results import main

    params, _, _ = _input(tmp_path, PROBES + POWDER)
    run(params)
    Path(params.trajectory_file).unlink()
    target = str(tmp_path / "new")
    monkeypatch.setattr("sys.argv", ["probe_results", params.out_files_name, "--output", target,
                                    "--density-weighting", "neutron_coherent", "--lengths", "B", "-1.2",
                                    "--components"])
    main()
    saved = load_spectra(target)
    meta = saved["metadata"]
    assert meta["window"] == "hann" and meta["elastic"] == "trajectory" and meta["hop"] == 3
    lengths = dict(zip(meta["species_labels"], map(complex, meta["neutron_lengths"])))
    assert lengths["B"] == -1.2
    with np.load(target + "_components.npz") as data:
        terms = data["contributions"]
        assert np.any(terms[1] < 0)
        np.testing.assert_allclose(terms.sum(axis=0), saved["sqw"], atol=1e-13)


def test_replot_without_trajectory(tmp_path):
    params, _, _ = _input(tmp_path, PROBES + POWDER)
    run(params)
    Path(params.trajectory_file).unlink()
    params.action = "plot"
    params.plot_formats = ["svg"]
    run(params)
    assert (tmp_path / "maps_comparison.svg").is_file()


def test_gpu_species_and_velocity_spectra(tmp_path):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("CUDA device required")
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA device unavailable: {error}")
    for settings in (PROBES + POWDER, VDOS):
        params, _, _ = _input(tmp_path, settings)
        compute = compute_vdos if params.method == "vdos" else compute_dsf
        cpu = compute(params)
        params.device = "gpu"
        gpu = compute(params)
        if params.method == "dsf":
            np.testing.assert_allclose(gpu["pair_density"], cpu["pair_density"], atol=1e-12)
            cpu, gpu = cpu["probe_spectra"], gpu["probe_spectra"]
        for probe in ("xray", "neutron_coherent", "neutron", "intrinsic", "equal"):
            if probe in cpu:
                np.testing.assert_allclose(gpu[probe], cpu[probe], atol=1e-12)
