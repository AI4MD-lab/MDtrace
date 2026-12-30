Coherent scattering and vibrational spectra
===========================================

Use ``mdtrace input.in`` with a trajectory at uniform time intervals and a
fixed periodic cell. The saved frame interval in fs is ``time_step`` multiplied
by ``output_data_stride``. List ``atom_types`` in ascending order of trajectory
type ID. GPUMD assigns these IDs in order of first appearance. Check the
element counts before comparing intensities. The worked inputs under
``examples/dsf/`` and ``examples/vdos/`` use a cubic test lattice. Replace its
three row vectors and atom labels with those of the simulation.

Single crystals and powders
---------------------------

The following settings compute number-density, coherent neutron and
nonresonant X-ray maps from one set of density amplitudes.

.. code-block:: text

   method = dsf
   density_weighting = equal neutron_coherent xray
   dsf_partials = 1
   spectrum_segment = 1000
   spectrum_hop = 500
   spectrum_window = hann
   spectrum_unit = meV
   dsf_elastic = trajectory

Choose a single entry to keep the usual file prefix, or supply several to
append each weighting name to the prefix. Use ``dsf_q_mode = path`` and
``dsf_q_offset = 2 0 0`` to shift the entire path by two reciprocal lattice
vectors along the first primitive axis. The scattering phase and the X-ray
form factor use the full momentum transfer, including that shift.

For crystal powders select ``dsf_q_mode = spherical``, ``dsf_sampling = crystal``
and supply ``prim_unitcell``. Set the radial limits and bin width in inverse
angstroms using ``dsf_q_min``, ``dsf_q_max`` and ``dsf_q_bin_width``.
Every primitive reflection contributes its own intensity. Up to
``dsf_directions`` other opposite-vector pairs are sampled per shell
(default 64, zero for all). Each sampled pair represents the ratio of available
to sampled ordinary pairs. The seed is ``dsf_seed``. Empty shells appear as gaps.
The default ``dsf_sampling = standard`` keeps the original MDtrace point budget.

For each species, MDtrace sums the phases of its atoms before the temporal FFT.
An upper-triangular pair spectrum stores the window average of
:math:`F_i F_j^*/(N L \sum_n w_n^2 \Delta E)` for a segment of length :math:`L`
with taper :math:`w`. Here :math:`N` counts all atoms. The coherent intensity is

.. math::

   S = \sum_i |a_i|^2 C_{ii}
     + 2 \sum_{i<j} \operatorname{Re}(a_i a_j^* C_{ij}).

The amplitudes are unity, the complex bound coherent neutron lengths in fm,
or the neutral-atom form factors in electrons. The program evaluates the
Waasmaier–Kirfel fit at each sampled momentum transfer before averaging
intensities. Its range is :math:`0 \leq Q/(4\pi) \leq 6` inverse angstroms.
The coefficient table includes its source and license. The neutron table
retains absorption-related imaginary parts where tabulated. Use
``neutron_lengths = B 5.30 As 6.58`` to reproduce real-amplitude conventions.
Changing the amplitudes preserves the dynamics of the original trajectory.

For total neutron scattering use ``density_weighting = neutron`` with the
original ``num_blocks`` workflow. It computes coherent, incoherent and summed
spectra, including the atom-wise self transforms. Particle currents,
``dsf_output_components`` and ``dsf_save_q_resolved`` also use that block
workflow with ``equal`` or ``neutron``. The coherent species FFT supports
``equal``, ``neutron_coherent`` and ``xray`` with density normalization.

Windowing and output
--------------------

* ``spectrum_segment`` sets the window length in frames. The hop defaults to
  half that length rounded down. A final incomplete window is discarded.
  Alternatively, use ``num_blocks`` for equal nonoverlapping segments.
* ``spectrum_window`` selects a periodic ``hann`` or the default ``boxcar``.
  ``dsf_elastic`` accepts ``keep``, ``trajectory`` (subtract the mean amplitude
  of all covered frames) and ``segment`` (subtract each segment mean).
  Segment subtraction suppresses slow fluctuations. The original
  ``dsf_subtract_mean`` flag remains available in place of ``dsf_elastic``.
* ``spectrum_unit`` selects THz (default) or meV. Both the energy grid and
  the density transform with :math:`E=hf` and :math:`S_E=S_f/h`.
  DSF files have frequency rows and Q columns. Use the accompanying
  ``.dsf_THz`` and ``.dsf_Qaxis`` files, plus ``.dsf_meV`` for meV runs.
  Units per atom are inverse energy, fm² per energy, or electrons² per
  energy. DSF uses both signs of frequency. The classical spectra precede
  detailed-balance and instrument corrections.
* For coherent maps, ``dsf_output_sem = 1`` uses the variation of shell
  intensities among nonoverlapping windows. One window or overlapping
  windows produce NaN uncertainties.
* ``action = plot`` reads saved results. For several probes, keep the same
  list of weightings to draw individual maps and a side-by-side comparison.
  Each probe has its own color scale. ``plot_formats = png pdf svg`` requests
  all three formats. The default is PNG.

Reweighting complex pair spectra
--------------------------------

The coherent workflow with ``dsf_partials = 1`` writes a shared
``<prefix>_partials.npy`` with axes (sampled vector, pair, frequency) and a
matching ``<prefix>_partials.npz`` containing the physical vectors, weights,
shells, axes and pair labels. Each complex entry costs 16 bytes. For powder
spectra, the opposite vector is restored from
:math:`C_{ij}(-\mathbf Q,E)=C_{ij}(\mathbf Q,-E)^*`.
A stored upper-triangle pair is counted once. The exported real interference
contributions include the conjugate partner and can be negative.

.. code-block:: bash

   python -m mdtrace.dsf.probe_results powder --output xmap --density-weighting xray --components
   python -m mdtrace.dsf.probe_results single --output nmap --density-weighting neutron_coherent --lengths B 5.30

The optional components archive stores ``contributions[pair, Q, frequency]``
and their sum ``spectrum[Q, frequency]``. For the original ``.dsf_blocks``
format with retained species pairs, use ``python -m mdtrace.dsf.postprocess``
with ``--density-weighting xray`` or ``--density-weighting neutron_coherent``.

Vibrational density of states
-----------------------------

``method = vdos`` uses the velocities saved with each frame. MDtrace removes
the instantaneous center-of-mass velocity by default. Use
``vdos_remove_com = 0`` to include translation. It sums the three Cartesian
velocity powers over atoms of each species and multiplies by their atomic
mass. Folding onto positive frequencies counts DC and the Nyquist bin once.
All partial spectra share one normalization. With ``prim_unitcell``, the default integral is
three times the number of atoms in that cell. Without a reference cell the
integral is three modes per atom. Set ``vdos_normalization = atom`` or
``vdos_normalization = primitive`` to select the convention explicitly.

.. code-block:: text

   vdos_weighting = intrinsic neutron xray
   vdos_partials = 1
   vdos_xray_q_range = 3 8
   vdos_xray_dq = 0.05

The generalized INS and IXS densities apply :math:`\sigma_i/M_i` and
:math:`\langle |f_i(Q)|^2\rangle/M_i` to the intrinsic elemental spectra.
Each total is rescaled to the same mode count. The neutron approximation
uses total bound scattering cross sections. The X-ray approximation
averages squared form factors over uniform Q intervals by midpoint
quadrature. To reproduce a discrete sampling distribution, replace the range
and step with ``vdos_xray_q = 2 6`` and optionally ``vdos_xray_weights = 1 3``.
The coherent maps above retain interatomic interference.

Use ``masses = B 10.81 As 74.9216`` (u) and ``cross_sections = B 5.24 As 5.5``
(barn) to supply or override constants. Labels must match ``atom_types``.
The total table is ``<prefix>.dat``. The optional ``<prefix>_partial.dat``
lists contributions by probe and species. Both start with energy in meV
and frequency in THz. Integrate all bins with the spacing in the selected
density unit. The archive retains intrinsic partials for offline reuse.

.. code-block:: bash

   python -m mdtrace.vdos.results vdos.npz --output other_q --probes intrinsic xray --q 2 6 --weights 1 3

The species amplitude kernel, window conventions, velocity estimator and
neutral-atom coefficients are adapted from MD-NS 1.3.0.post1.
See Waasmaier and Kirfel, Acta Crystallographica A **51**, 416–431 (1995),
`doi:10.1107/S0108767394013292 <https://doi.org/10.1107/S0108767394013292>`_,
and the `NIST neutron scattering tables <https://www.ncnr.nist.gov/resources/n-lengths/list.html>`_.
