import numpy as np
import matplotlib.pyplot as plt

plt.style.use(snakemake.params.mplstyle)

ndofs = snakemake.params.ndofs
n_seeds = snakemake.params.n_seeds
labels = {("HMCR", "autocorr"): r"HMCR, $p_H$", ("HMCR", "autocorr_born"): r"HMCR, $p_{\mathrm{Born}}$",
          ("RWR", "autocorr"): r"RWR, $p_H$", ("RWR", "autocorr_born"): r"RWR, $p_{\mathrm{Born}}$"}

fig, axes = plt.subplots(nrows=2, sharex=True)

# Inputs are ordered by method, distribution, ndof, seed. ESS averaged over walkers/sites and seeds.
paths = iter(snakemake.input)
for method in snakemake.params.analysis_mcmc_methods:
    for distribution in snakemake.params.distributions:
        data = [[np.load(next(paths)) for _ in range(n_seeds)] for _ in ndofs]
        axes[0].plot(ndofs, [np.mean([d["E_loc"].mean() for d in ds]) for ds in data], "o-", label=labels[(method, distribution)])
        axes[1].plot(ndofs, [np.mean([d["phi"].mean() for d in ds]) for ds in data], "o-", label=labels[(method, distribution)])

axes[0].legend()
axes[1].set_xticks(ndofs)
axes[1].set_xlabel("Number of sites")
axes[0].set_ylabel(r"ESS of $E_{\mathrm{loc}}$")
axes[1].set_ylabel(r"ESS of $\phi$")

fig.tight_layout()
fig.savefig(snakemake.output[0])
