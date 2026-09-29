import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
import numpy as np
import copy

from types import SimpleNamespace

import sys
sys.path.insert(0, snakemake.params.module_path)

from model import get_params, reshape_params, build_model
from integrator import Euler1
from physics import H, operator_expect, state_norm
from importance_sampling import continue_bounded_importance_sample_with_radial
from diffeq import F_imagt
from util import TimingLogger, tauint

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


sampling_rwr_sigma = snakemake.params.sampling_rwr_sigma
sampling_rwr_sweeps = snakemake.params.sampling_rwr_sweeps
sampling_sigma_radial = snakemake.params.sampling_sigma_radial
sampling_trajs_equilibrate = snakemake.params.sampling_trajs_equilibrate

sampling_shape = (n_samples, ndof)

torch.random.manual_seed(seed)
model = build_model(mdl_str, ndof, activation=snakemake.params.activation,
                    envelope=snakemake.params.envelope)


updates = []
M_R_log = []
E_L_R_log = []
model_log = []
sample_spaces = []

energies = np.zeros((steps, 1, 3))
ie_sample = np.zeros(steps)
acceptance_rates = np.zeros((steps, 2))


elmr_store = SimpleNamespace()

tl = TimingLogger(f"ITE {mdl_str}")


def restart_MCMC(betai, lbd, bare_mass, alpha_i, malpha_i):
    p = lambda x: torch.abs(H(x, model, bare_mass, betai, lbd, siteparity_alpha=alpha_i, momentum_alpha=malpha_i, momentum_k=kmom))**2
    # Coldstart
    # Need to ensure that no probability-zero configurations are included for HMC
    sample_space = torch.zeros(*sampling_shape, dtype=torch.double)
    sample_space, probability, ar = continue_bounded_importance_sample_with_radial(p, sample_space, boundary, sampling_rwr_sigma / 2, sampling_sigma_radial / 2, sampling_rwr_sweeps * 2)


    e_locals = np.zeros(sampling_trajs_equilibrate)
    phi0s = np.zeros(sampling_trajs_equilibrate)
    ars = np.zeros(sampling_trajs_equilibrate)


    for l in range(sampling_trajs_equilibrate):
        sample_space, probability, ar = continue_bounded_importance_sample_with_radial(p
                                                                                   , sample_space
                                                                                   , boundary
                                                                                   , sampling_rwr_sigma
                                                                                   , sampling_sigma_radial
                                                                                   , sampling_rwr_sweeps)
        phi0s[l] = sample_space[0,0].item()
        with torch.no_grad():
            e_locals[l] = H(sample_space[0:1], model, bare_mass, ainvsquared, lbd, siteparity_alpha=alpha_i, momentum_alpha=malpha_i, momentum_k=kmom).item()
        ars[l] = ar.mean()

    return sample_space, phi0s, e_locals, ars


def mcmc_traj(sample_space, betai, lbd, bare_mass, alpha_i, malpha_i):
    p = lambda x: torch.abs(H(x, model, bare_mass, betai, lbd, siteparity_alpha=alpha_i, momentum_alpha=malpha_i, momentum_k=kmom))**2
    sample_space, probability, ar = continue_bounded_importance_sample_with_radial(p
                                                                               , sample_space
                                                                               , boundary
                                                                               , sampling_rwr_sigma
                                                                               , sampling_sigma_radial
                                                                               , sampling_rwr_sweeps)
    return sample_space, probability, ar[1::2].mean(), ar[::2].mean()




# ramp_start_bare_mass: the ramp anchor is itself a renormalized quantity -- old code hardcoded
# the OLD-units mild-well mass (1.0), which after renormalization (a_Ib^2 = 18 -> 1) corresponds
# to 1/18 = 0.0555556 in the new units, not 1.0 (a literal "1" here is now an 18x-too-stiff well).
ramp_start_bare_mass = snakemake.params.ramp_start_bare_mass
betai = lambda i: ainvsquared * (i / steps)
bare_massi = lambda i: ramp_start_bare_mass * (1 - i / steps) + bare_mass * (i / steps)
lambdai = lambda i: lbd * (i / steps)
# The site-parity selector runs DOWNWARD, from ALPHA_START_FACTOR * alpha at i=0 to alpha at the
# end -- the opposite of every other coupling here. Two separate points.
#
# It needs no upward ramp. alpha*(1 + Parity) is a bounded operator -- spectrum {0, 2 alpha}, and
# <1 + Parity> in [0, 2] for any state -- so unlike bare_mass/lbd/beta it cannot produce the large
# local energies the ramp exists to avoid, however trivial H_0 still is.
#
# And ramping it up is actively harmful. The selector's whole job is to drive the state from the
# parity-even sector (the vacuum, which the warm-up produces) to the odd one, and that path runs
# through <Parity> = 0. Sitting at <Parity> = 0 there are two very different states: an honest
# superposition, which still has psi(-x) != 0 and keeps moving; and a ONE-SIDED state, whose
# support is disjoint from its mirror image. On the latter the selector term alpha*(psi(x) +
# psi(-x)) collapses to the constant alpha*psi(x), and a constant in H is absorbed whole into
# E_subtract -- so the selector exerts exactly zero force and the state is stuck there forever.
#
# Whether that trap is absorbing depends on the sampler. THIS stage samples |H psi|^2, and for a
# one-sided state H psi(-x) ~ alpha*psi(x) is LARGE: the mirror region keeps ~alpha^2/E^2 ~ 2% of
# the weight (measured: 2.19e-2), psi(-x) is evaluated where it matters, and the flow escapes.
# The Born-sampled stages that follow give that same region |psi(-x)|^2/|psi(x)|^2 ~ 1e-10 and are
# blind to it. So the even->odd crossing must be completed HERE, in the one stage that can still
# see its way out of the trap, and an elevated selector is what completes it: this is the only
# stage where over-driving the selector is free.
#
# Measured in explore/01_alphasiteparity (free branch, alpha = 0.942809, so the one-sided trap sits
# at alpha = 0.943 and pure even at 2 alpha = 1.886). Diagnostic is alpha*<1+Pi> at stage exit,
# always evaluated at the FULL alpha (see the energies[i,0,1] line below) so it is comparable
# across schedules. Six seeds; 1/4/6/12 are the ones that converged one-sided under the previous
# constant-alpha schedule, 2/11 are controls that converged correctly:
#
#              warm-up exit                excited-suppression exit
#   seed    const    lin f=8            const    lin f=8
#      2    1.667      0.032            0.774      0.018
#     11    1.636      0.027            0.180      0.002
#      1    1.732      0.105            1.090      0.011
#      4    1.818      0.159            1.117      0.045
#      6    1.849      0.879            1.426      0.335
#     12    1.534      0.121            1.026      0.072
#
# Under `const` the four seeds that ended up trapped are exactly the four that leave excited
# suppression ABOVE the trap value (1.026-1.426) while both controls leave below it (0.180, 0.774)
# -- so that exit value predicts the final outcome. Under the decreasing schedule all six leave far
# below it, five of them essentially pure odd. A linear decrease beat an exponential one on every
# seed at the same starting factor (exp f=8 gave 0.283-1.287 at warm-up exit), because f**(1-i/N)
# spends most of the window already near the final alpha.
#
# Seed 6 is the weak case: better by 4x but still 5-30x worse than the rest at both exits.
ALPHA_START_FACTOR = 8.0
alphai = lambda i: alpha * (ALPHA_START_FACTOR - (ALPHA_START_FACTOR - 1) * i / steps)
# malpha is NOT ramped: full strength from step 0. Adopted from the reference momentum workflows
# (03_0X_momentum_projector), whose warm-up records the same conclusion the alphai comment above
# reaches for site parity -- ramping a BOUNDED symmetry penalty in from zero weakens convergence to
# the target sector, because a penalty that is still too weak early on does not enforce it. Re P(p)
# is bounded exactly as alpha*(1 + Pi) is, so it needs no gentle approach for the reason bare_mass,
# lbd and beta do.
#
# For malpha there is a second, sharper reason not to start near zero. Re P(p) psi =
# (1/L) sum_n cos(pn) psi(T_n x) vanishes IDENTICALLY on a translation-invariant psi, because
# sum_n cos(2 pi k n / L) = 0 for k != 0 -- pointwise, not merely in expectation. The rest of the
# ramp is driving the state toward the vacuum, which IS translation invariant, so a malpha still
# near zero while that happens is the momentum analogue of the one-sided parity trap above: no
# force at all on exactly the state the other couplings are producing. What saves this stage, as
# with parity, is that it samples |H psi|^2, where the projector term feeds the sampling density.
malphai = lambda i: malpha

sample_space, phi02, e_locals, ars = restart_MCMC(betai(0), lambdai(0), bare_massi(0), alphai(0), malphai(0))
print(f"RWR: restarted AR:{ars.mean(): .2%}, tau_phi0={tauint(phi02): .2e}, tau_EL={tauint(e_locals): .2e}") 


simul_params = f"m_b={bare_mass:.2f},l_b={lbd:.2f},a_Ib={ainvsquared:.2f}"



tl.start()
for i in range(steps):
    with tl.time_section("importance sampling"):
        if i % restart_importance_sampling_every_n == 0 and i != 0:
            sample_space, phi02, e_locals, ars = restart_MCMC(betai(i), lambdai(i), bare_massi(i), alphai(i), malphai(i))
            print(f"RWR: restarted AR:{ars.mean(): .2%}, tau_phi0={tauint(phi02): .2e}, tau_EL={tauint(e_locals): .2e}")
        sample_space, probability, ar, arr = mcmc_traj(sample_space, betai(i), lambdai(i), bare_massi(i), alphai(i), malphai(i))
        acceptance_rates[i, 0] = ar
        acceptance_rates[i, 1] = arr
    sample_spaces.append(np.copy(sample_space.numpy()))
    prob = lambda _: 1 / probability / sampling_shape[0]

    params_before = get_params(model)

    with tl.time_section("integration step"):
        params_after = integrator(params_before, i * delta, delta, F_imagt, (model, sample_space, bare_massi(i), betai(i), lambdai(i), alphai(i), 0.0, regulator, svd_cut, elmr_store, malphai(i), kmom))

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
        energies[i, 0, 2] = (operator_expect(sample_space, model, lambda sps, psi: H(sps, psi, bare_massi(i), betai(i), lambdai(i), siteparity_alpha=alphai(i), momentum_alpha=malphai(i), momentum_k=kmom), prob)
                               / state_norm(sample_space, model, prob)).detach().to("cpu").numpy()

    sol = updates[-1]
    ie_sample[i] = torch.sum(torch.abs(M_R_log[-1] @ sol + E_L_R_log[-1])) / torch.sum(torch.abs(E_L_R_log[-1]))

    print(f"{simul_params: <34}[{i*delta:2.1f}] {(i+1) / steps * 100:5.1f} % <E>_r = {energies[i, 0, 0]:5.2f} (s); MFE = {ie_sample[i]: .3e}; AR: {acceptance_rates[i,0]*100:.1f}%, {acceptance_rates[i,1]*100:.1f}%       T: {tl.get_formatted_eta(i+1, steps)}    ", end="\n")
    if i % save_every_n == 0:
        model_log.append((i * delta, copy.deepcopy(model.state_dict())))

    if i in (2, steps // 4, steps // 2):
        tl.make_report()

model_log.append((i * delta, copy.deepcopy(model.state_dict())))
tl.make_report()

torch.save(model_log, snakemake.output[0])
np.save(snakemake.output[1], energies)
np.save(snakemake.output[2], ie_sample)
np.save(snakemake.output[3], acceptance_rates)
np.save(snakemake.output[4], np.array(sample_spaces))
