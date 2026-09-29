import numpy as np
import matplotlib.pyplot as plt

plt.style.use(snakemake.params.mplstyle)

e_b_methods = snakemake.params.e_b_methods
n_seeds = snakemake.params.n_seeds
tau = np.arange(int(snakemake.wildcards.steps)) * float(snakemake.wildcards.t_stop) / int(snakemake.wildcards.steps)

fig, (ax_norm, ax_energy) = plt.subplots(1, 2)

# Inputs are ordered by E_b method, then seed. Median and min-max over seeds; NaN after a crash.
for k, e_b in enumerate(e_b_methods):
    ln_norm = np.log([np.load(p) for p in snakemake.input.norm[k * n_seeds:(k + 1) * n_seeds]])
    energy = np.array([np.load(p)[:, 0, 0] for p in snakemake.input.energy[k * n_seeds:(k + 1) * n_seeds]])

    line, = ax_norm.plot(tau, np.nanmedian(ln_norm, 0), label=e_b)
    ax_norm.fill_between(tau, np.nanmin(ln_norm, 0), np.nanmax(ln_norm, 0), color=line.get_color(), alpha=0.3)
    line, = ax_energy.plot(tau, np.nanmedian(energy, 0), label=e_b)
    ax_energy.fill_between(tau, np.nanmin(energy, 0), np.nanmax(energy, 0), color=line.get_color(), alpha=0.3)

ax_norm.set_xlabel(r"$\tau$")
ax_norm.set_ylabel(r"$\ln(N_\tau / N_R)$")
ax_norm.legend()
ax_energy.set_xlabel(r"$\tau$")
ax_energy.set_ylabel(r"$E$")
ax_energy.legend()

fig.tight_layout()
fig.savefig(snakemake.output[0])
