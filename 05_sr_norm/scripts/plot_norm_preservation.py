import numpy as np
import matplotlib.pyplot as plt

plt.style.use(snakemake.params.mplstyle)

methods = snakemake.params.methods
delta_offsets = snakemake.params.delta_offsets

fig, axes = plt.subplots(1, 3)

for method, norm_ratio, energy, sweep in zip(methods, snakemake.input.norm_ratio, snakemake.input.energy, snakemake.input.sweep_norm_ratio):
    axes[0].plot(np.load(norm_ratio), label=method)
    axes[1].plot(np.load(energy), label=method)
    # Norm ratio at the end of the sweep segment; NaN if the run diverged.
    axes[2].plot(delta_offsets, np.load(sweep)[:, -1], "o-", label=method)

axes[0].set_yscale("log")
axes[0].set_xlabel("ITE step")
axes[0].set_ylabel(r"$\|\psi\|^2 / \|\psi_R\|^2$")
axes[1].set_xlabel("ITE step")
axes[1].set_ylabel(r"$E_0$")
axes[2].set_yscale("log")
axes[2].set_xlabel(r"$\Delta$")
axes[2].set_ylabel(r"$\|\psi\|^2 / \|\psi_R\|^2$ after 20 steps")
for ax in axes:
    ax.legend()

fig.tight_layout()
fig.savefig(snakemake.output[0])
