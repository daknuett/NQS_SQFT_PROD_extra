import torch
import numpy as np

import sys
sys.path.insert(0, snakemake.params.module_path)

from model import build_model
from physics import H, operator_expect, state_norm
from importance_sampling import continue_bounded_importance_sample_with_radial, radial_step, continue_bounded_importance_sample, HMC_step
from symplectic import LeapFrog
from util import tauint

ainvsquared = float(snakemake.wildcards.ainvsquared)
ndof = int(snakemake.wildcards.ndof)
alpha = float(snakemake.wildcards.alpha)
lbd = float(snakemake.wildcards.lbd)
bare_mass = float(snakemake.wildcards.bare_mass)
boundary = float(snakemake.wildcards.boundary)
n_samples = int(snakemake.wildcards.n_samples)
seed = int(snakemake.wildcards.seed)

sampling_hmc_delta = snakemake.params.sampling_hmc_delta
sampling_hmc_steps = snakemake.params.sampling_hmc_steps
sampling_rwr_sigma = snakemake.params.sampling_rwr_sigma
sampling_rwr_sweeps = snakemake.params.sampling_rwr_sweeps
sampling_sigma_radial = snakemake.params.sampling_sigma_radial
sampling_trajs_equilibrate = snakemake.params.sampling_trajs_equilibrate
n_draws = snakemake.params.n_draws

sampling_shape = (n_samples, ndof)

torch.manual_seed(seed)
model = build_model(snakemake.wildcards.model_layout, ndof)
model_log = torch.load(snakemake.input[0], weights_only=True)
model.load_state_dict(model_log[-1][1])

p = lambda x: torch.abs(H(x, model, bare_mass, ainvsquared, lbd, siteparity_alpha=alpha))**2
S = lambda x: -torch.log(p(x))


def mcmc_traj(sample_space):
    match snakemake.wildcards.analysis_mcmc_method:
        case "RWR":
            sample_space, probability, ar = continue_bounded_importance_sample(p, sample_space, boundary, sampling_rwr_sigma, sampling_rwr_sweeps)
            sample_space, arr = radial_step(p, sample_space, boundary, sampling_sigma_radial)
            return sample_space, probability
        case "HMCR":
            sample_space, ar = HMC_step(S, sample_space, sampling_hmc_delta, sampling_hmc_steps, LeapFrog(), boundary=boundary)
            sample_space, arr = radial_step(p, sample_space, boundary, sampling_sigma_radial)
            probability = p(sample_space)
            return sample_space, probability


# Coldstart followed by equilibration on the sampler under study
sample_space = torch.zeros(*sampling_shape, dtype=torch.double)
sample_space, probability, ar = continue_bounded_importance_sample_with_radial(p, sample_space, boundary, sampling_rwr_sigma / 8, sampling_sigma_radial / 8, sampling_rwr_sweeps * 8)

for _ in range(sampling_trajs_equilibrate):
    sample_space, probability = mcmc_traj(sample_space)


H_op = lambda sps, psi: H(sps, psi, bare_mass, ainvsquared, lbd)

phi = np.zeros((n_draws, n_samples, ndof))
E_loc = np.zeros((n_draws, n_samples))
H_exp = np.zeros(n_draws)

for i in range(n_draws):
    sample_space, probability = mcmc_traj(sample_space)
    prob = lambda _: 1 / probability / n_samples

    phi[i] = sample_space.numpy()
    with torch.no_grad():
        E_loc[i] = H_op(sample_space, model).numpy()
        H_exp[i] = (operator_expect(sample_space, model, H_op, prob) / state_norm(sample_space, model, prob)).item()

    print(f"{snakemake.wildcards.analysis_mcmc_method}[ndof={ndof}, alpha={alpha}] {(i+1) / n_draws * 100:5.1f} %  <H> = {H_exp[i]: .4f}")


# per-site tauint averaged over walkers; per-walker tauint for E_loc; single tauint for <H>
tauint_phi = np.apply_along_axis(tauint, 0, phi).mean(axis=0)
tauint_E_loc = np.apply_along_axis(tauint, 0, E_loc)
tauint_H = tauint(H_exp)

ess_phi = n_draws / (1 + 2 * tauint_phi)
ess_E_loc = n_draws / (1 + 2 * tauint_E_loc)
ess_H = n_draws / (1 + 2 * tauint_H)

torch.save({"phi": torch.from_numpy(phi), "E_loc": torch.from_numpy(E_loc), "H_exp": torch.from_numpy(H_exp)}, snakemake.output[0])
np.savez(snakemake.output[1], phi=tauint_phi, E_loc=tauint_E_loc, H=tauint_H)
np.savez(snakemake.output[2], phi=ess_phi, E_loc=ess_E_loc, H=ess_H)
