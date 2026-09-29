import numpy as np
import matplotlib.pyplot as plt

plt.style.use(snakemake.params.mplstyle)

plt.rcParams["text.latex.preamble"] = r"\usepackage{braket}"

model_layouts = snakemake.params.model_layouts
methods = snakemake.params.methods
n_seeds = snakemake.params.n_seeds
delta = snakemake.params.delta
method_labels = {"baseline": r"Bias Energy $E_b = \braket{H} + \gamma \log(N_R/N_\tau)$", "centered": "Stochastic reconfiguration"}

fig, ax = plt.subplots(figsize=(8,4.5))
ax.set_yscale("log")

# Inputs are ordered by model, method, seed. Median and min-max over seeds; NaN after a divergence.
k = 0
for model_layout in model_layouts:
    for method in methods:
        norm = np.array([np.load(p) for p in snakemake.input.norm_ratio[k * n_seeds:(k + 1) * n_seeds]])
        k += 1
        tau = np.arange(norm.shape[1]) * delta
        # line, = ax.plot(tau, np.nanmedian(norm, 0), label=f"{model_layout}: {method_labels[method]}")
        line, = ax.plot(tau, np.nanmedian(norm, 0), label=method_labels[method])
        ax.fill_between(tau, np.nanmin(norm, 0), np.nanmax(norm, 0), color=line.get_color(), alpha=0.3)
    # y limits of the first model; later models (C8R4) have seeds that blow up far outside.
    if model_layout == model_layouts[0]:
        ylim = ax.get_ylim()

ax.set_ylim(ylim)
ax.set_xlabel(r"$\tau$")
ax.set_ylabel(r"$\|\Psi\|^2 / \|\Psi_R\|^2$")
ax.legend(loc="lower left")

fig.tight_layout()
fig.savefig(snakemake.output[0])
