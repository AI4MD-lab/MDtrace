Introduction
============

MDtrace analyzes density fluctuations, atomic vibrations and particle currents
in molecular dynamics trajectories. It samples reciprocal-space paths for
single crystals and spherical shells for powders and amorphous materials.

The current implementation provides coherent, incoherent and self spectra,
longitudinal/transverse number-current spectra, element-pair decomposition,
neutron and X-ray reweighting, and independent spectral post-processing. See
:doc:`dsf_workflow` for definitions and :doc:`probe_spectra` for coherent
scattering maps and vibrational densities of states.

Use a fixed, fully periodic cell and uniformly sampled frames. Currents and VDOS
require velocities. The NumPy and CuPy implementations read native NetCDF or
text trajectories converted to a NetCDF cache. EELS remains planned.

SED computation, peak fitting and phonon-lifetime output are provided separately
by `pySED <https://pysed.readthedocs.io/>`_. This development change does not
modify existing trajectories or previously calculated SED results.
