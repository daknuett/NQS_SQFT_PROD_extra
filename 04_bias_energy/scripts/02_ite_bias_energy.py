import os

import torch
import numpy as np
import copy

from types import SimpleNamespace

import sys
sys.path.insert(0, snakemake.params.module_path)

from model import get_params, reshape_params, build_model
from integrator import Euler1
from physics import H, operator_expect, state_norm
from importance_sampling import continue_bounded_importance_sample_with_radial, HMC_step, radial_step, continue_bounded_importance_sample
from diffeq import F_imagt_reweighted
from util import TimingLogger, tauint
from symplectic import LeapFrog

torch.set_num_threads(1)


ainvsquared = float(snakemake.wildcards.ainvsquared)
svd_cut = snakemake.params.svd_cut
regulator = snakemake.params.regulator
seed = int(snakemake.wildcards.seed)
ndof = int(snakemake.wildcards.ndof)
alpha = float(snakemake.wildcards.alpha)
malpha = float(snakemake.wildcards.malpha)
kmom = int(snakemake.wildcards.kmom)
lbd = float(snakemake.wildcards.lbd)
bare_mass = float(snakemake.wildcards.bare_mass)

mdl_str = snakemake.wildcards.model_layout
# SCE, APN, APNL, or a number: the constant bias energy E_b
e_b = snakemake.wildcards.e_b

integrator = Euler1()
save_every_t = snakemake.params.save_every_t

torch.manual_seed(seed)


t_stop = float(snakemake.wildcards.t_stop)
steps = int(snakemake.wildcards.steps)
delta = t_stop / steps
save_every_n = int(save_every_t / delta)
restart_importance_sampling_every_n = int(snakemake.params.restart_importance_sampling_every_t / delta)

n_samples = int(snakemake.wildcards.n_samples)
boundary = float(snakemake.wildcards.boundary)
sampling_shape = (n_samples, ndof)
sampling_hmc_delta = snakemake.params.sampling_hmc_delta
sampling_hmc_steps = snakemake.params.sampling_hmc_steps
sampling_rwr_sigma = snakemake.params.sampling_rwr_sigma
sampling_rwr_sweeps = snakemake.params.sampling_rwr_sweeps
sampling_sigma_radial = snakemake.params.sampling_sigma_radial
sampling_trajs_equilibrate = snakemake.params.sampling_trajs_equilibrate
sampling_trajs_decorr = snakemake.params.sampling_trajs_decorr


torch.random.manual_seed(seed)
model = build_model(mdl_str, ndof, activation=snakemake.params.activation,
                    envelope=snakemake.params.envelope)


updates = []
M_R_log = []
E_L_R_log = []
model_log = []

# NaN after an SVD crash / breakdown
energies = np.full((steps, 1, 3), np.nan)
energy_subtract = np.full(steps, np.nan)
state_norm_log = np.full(steps, np.nan)
ie_sample = np.full((steps, 4), np.nan)
crashed_at = -1


def sampling_probability():
    # pbornrw: sample from the Born distribution p_born = |psi|^2
    # (instead of the |H psi|^2 distribution used in 06 / during the initial ITE).
    return lambda x: torch.abs(model(x))**2


def restart_MCMC(ainvsquared, mcmc_method):
    p = sampling_probability()
    S = lambda x: -torch.log(p(x))
    # Coldstart
    # Need to ensure that no probability-zero configurations are included for HMC
    sample_space = torch.zeros(*sampling_shape, dtype=torch.double)
    sample_space, probability, ar = continue_bounded_importance_sample_with_radial(p, sample_space, boundary, sampling_rwr_sigma / 8, sampling_sigma_radial / 8, sampling_rwr_sweeps * 8)


    e_locals = np.zeros(sampling_trajs_equilibrate)
    phi0s = np.zeros(sampling_trajs_equilibrate)
    ars = np.zeros(sampling_trajs_equilibrate)


    match mcmc_method:
        case "RRW":
            for l in range(sampling_trajs_equilibrate):
                sample_space, probability, ar = continue_bounded_importance_sample_with_radial(p
                                                                                           , sample_space
                                                                                           , boundary
                                                                                           , sampling_rwr_sigma
                                                                                           , sampling_sigma_radial
                                                                                           , sampling_rwr_sweeps)
                phi0s[l] = sample_space[0,0].item()
                with torch.no_grad():
                    e_locals[l] = H(sample_space[0:1], model, bare_mass, ainvsquared, lbd, siteparity_alpha=alpha, momentum_alpha=malpha, momentum_k=kmom).item()
                ars[l] = ar.mean()
        case "RWR":
            for l in range(sampling_trajs_equilibrate):
                sample_space, probability, ar = continue_bounded_importance_sample(p
                                                                                           , sample_space
                                                                                           , boundary
                                                                                           , sampling_rwr_sigma
                                                                                           , sampling_rwr_sweeps)
                sample_space, arr = radial_step(p
                                               , sample_space, boundary, sampling_sigma_radial
                                               )
                phi0s[l] = sample_space[0,0].item()
                with torch.no_grad():
                    e_locals[l] = H(sample_space[0:1], model, bare_mass, ainvsquared, lbd, siteparity_alpha=alpha, momentum_alpha=malpha, momentum_k=kmom).item()
                ars[l] = ar.mean()

        case "HMCR":
            for l in range(sampling_trajs_equilibrate):
                sample_space, ar = HMC_step(S, sample_space, sampling_hmc_delta, sampling_hmc_steps, LeapFrog(), boundary=boundary)
                sample_space, arr = radial_step(p
                                               , sample_space, boundary, sampling_sigma_radial
                                               )
                phi0s[l] = sample_space[0,0].item()
                with torch.no_grad():
                    e_locals[l] = H(sample_space[0:1], model, bare_mass, ainvsquared, lbd, siteparity_alpha=alpha, momentum_alpha=malpha, momentum_k=kmom).item()
                ars[l] = ar

    return sample_space, phi0s, e_locals, ars


def mcmc_traj(sample_space, ainvsquared, mcmc_method):
    p = sampling_probability()
    S = lambda x: -torch.log(p(x))
    match mcmc_method:
        case "RRW":
            sample_space, probability, ar = continue_bounded_importance_sample_with_radial(p
                                                                                       , sample_space
                                                                                       , boundary
                                                                                       , sampling_rwr_sigma
                                                                                       , sampling_sigma_radial
                                                                                       , sampling_rwr_sweeps)
            return sample_space, probability, ar[1::2].mean(), ar[::2].mean()
        case "RWR":
            sample_space, probability, ar = continue_bounded_importance_sample(p
                                                                                       , sample_space
                                                                                       , boundary
                                                                                       , sampling_rwr_sigma
                                                                                       , sampling_rwr_sweeps)
            sample_space, arr = radial_step(p
                                           , sample_space, boundary, sampling_sigma_radial
                                           )
            return sample_space, probability, ar.mean(), arr
        case "HMCR":
            sample_space, ar = HMC_step(S, sample_space, sampling_hmc_delta, sampling_hmc_steps, LeapFrog(), boundary=boundary)
            sample_space, arr = radial_step(p
                                           , sample_space, boundary, sampling_sigma_radial
                                           )
            with torch.no_grad():
                probability = p(sample_space)
            return sample_space, probability, ar, arr


mdl_log_old = torch.load(snakemake.input[0], weights_only=True)

model.load_state_dict(mdl_log_old[-1][1])


tl = TimingLogger(f"ITE {mdl_str}")
# Coldstart, switch to HMCR
sample_space, phi02, e_locals, ars = restart_MCMC(ainvsquared, "HMCR")
print(f"HMCR: restarted AR:{ars.mean(): .2%}, tau_phi0={tauint(phi02): .2e}, tau_EL={tauint(e_locals): .2e}")
sample_space, probability, ar, arr = mcmc_traj(sample_space, ainvsquared, "HMCR")

sample_space_ref = torch.clone(sample_space)
probability_ref = torch.clone(probability)
prob_ref = lambda _: 1 / probability_ref / sampling_shape[0]

with torch.no_grad():
    norm_ref = state_norm(sample_space_ref, model, prob_ref)
    e_subtract = float((operator_expect(sample_space_ref, model, lambda sps, psi: H(sps, psi, bare_mass, ainvsquared, lbd, siteparity_alpha=alpha, momentum_alpha=malpha, momentum_k=kmom), prob_ref)
                               / state_norm(sample_space_ref, model, prob_ref)).detach().to("cpu").numpy())
if e_b not in ("SCE", "APN", "APNL"):
    e_subtract = float(e_b)

simul_params = f"m_b={bare_mass:.2f},l_b={lbd:.2f},a_Ib={ainvsquared:.2f},a={alpha:.2f},ma={malpha:.2f},k={kmom}"

elmr_store = SimpleNamespace()

tl.start()
for i in range(steps):
    with tl.time_section("importance sampling"):
        if i % restart_importance_sampling_every_n == 0 and i != 0:
            sample_space, phi02, e_locals, ars = restart_MCMC(ainvsquared, "HMCR")
            print(f"HMCR: restarted AR:{ars.mean(): .2%}, tau_phi0={tauint(phi02): .2e}, tau_EL={tauint(e_locals): .2e}")
        for _ in range(sampling_trajs_decorr):
            sample_space, probability, ar, arr = mcmc_traj(sample_space, ainvsquared, "HMCR")
    prob = lambda _: 1 / probability / sampling_shape[0]

    with torch.no_grad():
        norm_here = state_norm(sample_space_ref, model, prob_ref)

    if e_b in ("APN", "APNL"):
        e_subtract += snakemake.params.esubtract_dampening * torch.log(norm_ref / norm_here)
    state_norm_log[i] = norm_here / norm_ref
    energy_subtract[i] = e_subtract


    params_before = get_params(model)

    with tl.time_section("integration step"):
        e_subtract = float(e_subtract)
        try:
            params_after = integrator(params_before, i * delta, delta, F_imagt_reweighted, (model, sample_space, bare_mass, ainvsquared, lbd, alpha, e_subtract, regulator, svd_cut, prob, elmr_store, malpha, kmom))
        except torch.linalg.LinAlgError:
            params_after = params_before * np.nan
    if not torch.isfinite(params_after).all():
        crashed_at = i
        print(f"SVD crash / breakdown at step {i}")
        break

    M_R_log = [elmr_store.M_R]
    E_L_R_log = [elmr_store.E_L_R]


    for p, pdn in zip(model.parameters(), reshape_params(params_after, model)):
        p.data = pdn
        p.grad = None

    updates.append((params_after - params_before) / delta)

    with torch.no_grad():
        energies[i, 0, 0] = (operator_expect(sample_space, model, lambda sps, psi: H(sps, psi, bare_mass, ainvsquared, lbd), prob)
                               / state_norm(sample_space, model, prob)).detach().to("cpu").numpy()
        energies[i, 0, 1] = (operator_expect(sample_space, model, lambda sps, psi: H(sps, psi, bare_mass, ainvsquared, lbd, siteparity_alpha=alpha, momentum_alpha=malpha, momentum_k=kmom), prob)
                               / state_norm(sample_space, model, prob)).detach().to("cpu").numpy()
        energies[i, 0, 2] = (operator_expect(sample_space, model, lambda sps, psi: H(sps, psi, bare_mass, ainvsquared, lbd, siteparity_alpha=alpha, momentum_alpha=malpha, momentum_k=kmom, E_subtract=e_subtract), prob)
                               / state_norm(sample_space, model, prob)).detach().to("cpu").numpy()
        if e_b == "APNL":
            e_subtract = energies[i, 0, 1]
        if e_b == "SCE":
            e_subtract = snakemake.params.e_subtract_damping * e_subtract + (1 - snakemake.params.e_subtract_damping) * energies[i, 0, 1]

    sol = updates[-1]
    ie_sample[i,0] = torch.sum(torch.abs(M_R_log[-1] @ sol + E_L_R_log[-1]))**2 / torch.sum(torch.abs(E_L_R_log[-1]))**2
    ie_sample[i,1] = torch.sum(torch.abs(M_R_log[-1] @ sol + E_L_R_log[-1]))**2
    ie_sample[i,2] = torch.sum(torch.abs(E_L_R_log[-1]))**2
    # <(sum_k theta_dot_k d_k + H)Psi|(sum_k theta_dot_k d_k + H)Psi> / <Psi|Psi>, i.e. Sum_i |r_i|^2 / <Psi|Psi>, r_i already reweighted by sqrt(p(x_i))
    with torch.no_grad():
        ie_sample[i,3] = torch.sum(torch.abs(M_R_log[-1] @ sol + E_L_R_log[-1])**2) / state_norm(sample_space, model, prob)

    print(f"{simul_params: <48}[{i*delta:2.1f}] {(i+1) / steps * 100:5.1f} % <E>_r = {energies[i, 0, 0]:5.2f} (s); MFE = {ie_sample[i,0]: .3e}; AR: {ar:.2f}, {arr:.2f};      T: {tl.get_formatted_eta(i+1, steps)}    ", end="\n")
    if i % save_every_n == 0:
        model_log.append((i * delta, copy.deepcopy(model.state_dict())))

    if i in (2, steps // 4, steps // 2):
        tl.make_report()

model_log.append((i * delta, copy.deepcopy(model.state_dict())))
tl.make_report()

torch.save(model_log, snakemake.output[0])
np.save(snakemake.output[1], energies)
np.save(snakemake.output[2], ie_sample)
np.save(snakemake.output[3], energy_subtract)
np.save(snakemake.output[-1], np.array(crashed_at))
np.save(snakemake.output[4], state_norm_log)
