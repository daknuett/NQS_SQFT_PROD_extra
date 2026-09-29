import numpy as np
import matplotlib.pyplot as plt

plt.style.use(snakemake.params.mplstyle)

variants = snakemake.params.variants
n_seeds = snakemake.params.n_seeds
tau = np.arange(int(snakemake.wildcards.steps)) * float(snakemake.wildcards.t_stop) / int(snakemake.wildcards.steps)

fig, axes = plt.subplots(2, len(variants), sharex=True, sharey="row")

# Inputs are ordered by variant, then seed. One line per seed.
for k, variant in enumerate(variants):
    seeds = slice(k * n_seeds, (k + 1) * n_seeds)
    n_crashed = sum(np.load(p) >= 0 for p in snakemake.input.crashed_at[seeds])
    for p in snakemake.input.energy[seeds]:
        axes[0, k].plot(tau, np.load(p)[:, 0, 0])
    for p in snakemake.input.mfe[seeds]:
        axes[1, k].plot(tau, np.load(p)[:, 3])
    axes[0, k].set_title(f"{variant}: {n_crashed}/{n_seeds} crashed")
    axes[1, k].set_xlabel(r"$\tau$")

axes[0, 0].set_ylabel(r"$E$")
axes[1, 0].set_ylabel("manifold error")
axes[1, 0].set_yscale("log")
# Blown-up runs would otherwise set the range.
axes[0, 0].set_ylim(snakemake.params.e_0 - 0.5, snakemake.params.e_0 + 5)
axes[1, 0].set_ylim(1e-5, 1e2)

fig.tight_layout()
fig.savefig(snakemake.output[0])
