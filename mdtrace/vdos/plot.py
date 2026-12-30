"""Plot any saved VDOS archive without opening the trajectory."""

import numpy as np


def plot_vdos(params):
    import sys
    if not params.if_show_figures and "matplotlib.pyplot" not in sys.modules:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prefix = params.out_files_name
    with np.load(prefix + ".npz") as data:
        probes = data["probes"]
        energy = data["unit"] == "mev"
        x = data["energy"] if energy else data["frequency"]
        unit = "meV" if energy else "THz"
        fig, axes = plt.subplots(len(probes), 1, sharex=True, squeeze=False,
                                 figsize=(6.4, 2.6 * len(probes)), layout="constrained")
        for ax, probe in zip(axes[:, 0], probes):
            ax.plot(x, data[probe], color="black", lw=1.6, label="Total")
            if params.vdos_partials:
                for label, partial in zip(data["species"], data[probe + "_partial"]):
                    ax.plot(x, partial, lw=1, label=label)
            ax.set_title({"intrinsic": "Intrinsic", "neutron": "INS", "xray": "IXS"}[probe], loc="left")
            ax.set(xlim=(0, x[-1]), ylim=(0, None), ylabel=f"VDOS (modes/{unit})")
            ax.legend(frameon=False, ncol=3)
        axes[-1, 0].set_xlabel("Energy (meV)" if energy else "Frequency (THz)")
        for extension in params.plot_formats:
            fig.savefig(f"{prefix}.{extension}", dpi=300)
        if params.if_show_figures:
            plt.show()
        plt.close(fig)
