Input parameters
================

An input file contains ``name = value`` entries. Blank lines and text after
``#`` are ignored. Run ``mdtrace input.in``; without an argument, only
``input.in`` is selected. The default method is ``dsf``.

Common parameters
-----------------

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Parameter
     - Default
     - Meaning
   * - ``action``
     - ``thinking``
     - thinking, compute, or plot. Thinking checks settings and source changes before reusing spectra.
   * - ``method``
     - ``dsf``
     - Choose ``dsf`` for scattering or ``vdos`` for the vibrational density of states.
   * - ``device``
     - ``cpu``
     - Use ``cpu`` for NumPy or ``gpu`` for CuPy on one CUDA GPU.
   * - ``trajectory_file``
     - ``dump.xyz``
     - XYZ, LAMMPS dump or NetCDF. Relative paths resolve against the control file.
   * - ``out_files_name``
     - ``mdtrace``
     - Result prefix; relative paths resolve against the working directory.
   * - ``lammps_unit``
     - ``metal``
     - metal or real velocity convention; the reader converts velocities to m/s.
   * - ``trajectory_read_mode``
     - ``cache``
     - Both methods require cache. MDtrace reads native NetCDF directly and converts text files.
   * - ``trajectory_prefetch``
     - ``1``
     - Prefetch one small frame batch for density/current DSF; atom-wise spectra keep the full-block path.
   * - ``netcdf_compression_level``
     - ``1``
     - Integer zlib level 0 through 9. Zero disables text-cache compression.
   * - ``netcdf_batch_size``
     - ``64``
     - Positive frame count per conversion batch; independent of statistical blocks.
   * - ``time_step``
     - ``0``
     - MD integration step in fs; positive for computation.
   * - ``output_data_stride``
     - ``0``
     - MD steps between saved frames; positive for computation.
   * - ``num_blocks``
     - ``5``
     - Equal nonoverlapping blocks. Use ``spectrum_segment`` to specify the length in frames instead.
   * - ``max_cores``
     - ``4``
     - Maximum DSF worker processes; actual count respects CPU and memory limits.
   * - ``prim_unitcell``
     - ``None``
     - Nine row-vector components in angstroms for fractional Q, paths, crystal powders or primitive-cell VDOS.

See :doc:`probe_spectra` for window length, overlap, units, VDOS parameters
and probe weights.

DSF parameters
--------------

See :doc:`dsf_workflow` for all DSF sampling, weighting, normalization, current,
partial-spectrum and plotting options. ``if_show_figures = 0`` saves and closes
plots; set it to ``1`` for interactive display. Boolean inputs accept 0 or 1.
No basis file, equilibrium-site map or phonon eigenvector is required.

Trajectory caches
-----------------

Text conversion and compression use pySED's public I/O interface. MDtrace keeps
the ``<trajectory-name>.mdtrace.nc`` cache filename, while new caches carry
``pysed_*`` provenance. Checked GPUMD conversion retains each frame's actual
cell and verifies its property layout. DSF rejects variable cells as before.

When given the original text file, an old MDtrace cache or an unchecked pySED
GPUMD cache is rebuilt once; subsequent matching runs reuse it. A completed
legacy MDtrace v3 cache can still be supplied directly as a trajectory. Older
or incomplete conversions are rejected. An unchecked pySED GPUMD cache supplied
directly must instead be regenerated from the original text. Native NetCDF
does not need conversion metadata. Existing result files are not migrated.

The saved-frame interval is ``time_step * output_data_stride`` in fs. A single
statistical block cannot estimate SEM. Conversion batch size and compression
affect trajectory I/O, not the DSF normalization or block definitions.

The direct text and prefetch helpers remain in the Python I/O layer for
compatibility. They are not used by the current DSF workflow.
