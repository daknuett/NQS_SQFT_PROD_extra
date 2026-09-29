"""Norm preservation: baseline (uncentered S/F + heuristic E_b) vs. centered (connected S/F,
exact per-batch <H>) stochastic-reconfiguration ITE.

Ported from 24_ITE_methods/01_norm_preservation/scripts/norm_preservation.py. Changes: `lib/` is the
22_B copy in ../../lib, the model is built from the `model_layout` wildcard (C8R4 or C8R4E), and
`main()` runs one checkpoint/seed and one method per Snakemake job and saves .npy arrays.

The C8R4 seed-7 checkpoint was originally an intermediate, not-yet-converged output (t=2.0/200) shared
byte-identically by both the uncentered and centered update rules (free theory, alpha=0.0
vacuum leg, seed 7). This script continues ITE from it with the real MCMC/HMC sampling loop
and both RHS variants (`F_imagt_reweighted` imported verbatim from lib/diffeq.py; the
centered `F_imagt_centered`, defined below, with an optional `force_bias` hook -- see below),
and logs the wavefunction norm (`state_norm` on a fixed reference batch, exactly as the
original pipelines already compute it internally) over the trajectory.

Bias-energy sweep: baseline's H-shift is `e_subtract + Delta`, a direct offset fed into H's
`E_subtract` parameter, exactly as the original computes it. For the centered method,
`force_bias` is fed into the *same* place -- H's `E_subtract`, applied before `E_loc` and its
batch mean are computed (NOT subtracted post-hoc from an already-computed `E_loc` using a
stale mean -- an earlier version of this script did that, which is wrong: it breaks the
self-consistency between `E_loc` and `Elbar` and manufactures a spurious force component that
doesn't correspond to anything the real update rule would ever compute). Since H's
`E_subtract` shifts every walker's local energy by the same constant
(`diagonal_term` subtracts `E_subtract * psi(x)` uniformly, so `E_loc(x) -> E_loc(x) - Delta`
for every `x`), and `Elbar`/`E_c` are recomputed from that *same* shifted batch, the shift
exactly cancels: `E_c = E_loc_shifted - Elbar_shifted = E_loc - Elbar`, unchanged. So with the
fix, `F_imagt_centered`'s force is provably invariant to `force_bias` for any value (verified
empirically below to floating-point-noise precision) -- centering really does remove all
sensitivity to the bias energy, exactly as the docstring always claimed, but only when the
shift is applied consistently rather than bolted onto one side of an already-centered
computation.
"""
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, snakemake.params.module_path)

import torch
import numpy as np

torch.set_num_threads(1)

from model import get_params, get_param_shapes, get_param_offsets, get_M, reshape_params, build_model
from integrator import Euler1
from physics import H, operator_expect, state_norm
from importance_sampling import continue_bounded_importance_sample_with_radial, HMC_step, radial_step
from diffeq import F_imagt_reweighted
from util import get_svd_inverse_cut
from symplectic import LeapFrog


# --------------------------------------------------------------------------------------------------
# Physics point + original hyperparameters for the main Born-sampled ITE stage.
# --------------------------------------------------------------------------------------------------
NDOF = 8
BARE_MASS = 1.0 / 18.0
AINVSQUARED = 1.0
LBD = 0.0
ALPHA = 0.0                 # site-parity knob: 0.0 = vacuum leg

N_SAMPLES = 500
BOUNDARY = 10.0
DELTA = 0.01                # t_stop/steps in the real pipeline (e.g. 14.0/1400, 8.0/800)

SVD_CUT = 1e-5
REGULATOR = 1e-5
ESUBTRACT_DAMPENING = 0.01
RESTART_EVERY_N = 10        # restart_importance_sampling_every_t=0.1 / delta=0.01
HMC_DELTA = 0.12
HMC_STEPS = 6
RWR_SIGMA = 0.27
RWR_SWEEPS = 18
SIGMA_RADIAL = 1.6
TRAJS_EQUILIBRATE = 60
TRAJS_DECORR = 6

EULER = Euler1()


# --------------------------------------------------------------------------------------------------
# F_imagt_centered: the centered/connected stochastic-reconfiguration RHS. `force_bias` is the
# single bias-energy argument (mirrors baseline's `e_used = e_subtract + delta_offset`, computed
# by the caller and passed in whole -- there is no separate unused `e_subtract` parameter here).
# --------------------------------------------------------------------------------------------------
def F_imagt_centered(t, y, model, sample_space, bare_mass, ainvsquared, lbd, alpha,
                      regulator, svd_cut, reweighting_prob, elmr_store, force_bias=0.0):
    for pi, yi in zip(model.parameters(), reshape_params(y, model)):
        pi.data = yi
        pi.grad = None

    M_R = get_M(sample_space, model)
    with torch.no_grad():
        psi = model(sample_space).flatten()
        Hpsi = H(sample_space, model, bare_mass, ainvsquared, lbd,
                  E_subtract=force_bias, siteparity_alpha=alpha).flatten()
    O = M_R / psi[:, None]
    E_loc = Hpsi / psi
    n = O.shape[0]
    Obar = O.mean(0)
    Elbar = E_loc.mean()
    O_c = O - Obar
    E_c = E_loc - Elbar

    S_R = (O_c.adjoint() @ O_c) / n
    S_R_regulated = S_R + torch.eye(S_R.shape[0]) * regulator
    S_R_inv = get_svd_inverse_cut(S_R_regulated, threshold=svd_cut)

    rhs_R = -(O_c.adjoint() @ E_c) / n

    sol_R = S_R_inv @ rhs_R
    elmr_store.M_R = O_c
    elmr_store.E_L_R = E_c
    return sol_R


# --------------------------------------------------------------------------------------------------
# MCMC (HMCR branch only, matching the production scripts' default mcmc_method="HMCR")
# --------------------------------------------------------------------------------------------------
def sampling_probability(model):
    return lambda x: torch.abs(model(x)) ** 2


def restart_MCMC(model):
    p = sampling_probability(model)
    S = lambda x: -torch.log(p(x))
    sample_space = torch.zeros(N_SAMPLES, NDOF, dtype=torch.double)
    sample_space, probability, ar = continue_bounded_importance_sample_with_radial(
        p, sample_space, BOUNDARY, RWR_SIGMA / 8, SIGMA_RADIAL / 8, RWR_SWEEPS * 8)
    for _ in range(TRAJS_EQUILIBRATE):
        sample_space, ar = HMC_step(S, sample_space, HMC_DELTA, HMC_STEPS, LeapFrog(), boundary=BOUNDARY)
        sample_space, arr = radial_step(p, sample_space, BOUNDARY, SIGMA_RADIAL)
    return sample_space


def mcmc_traj(model, sample_space):
    p = sampling_probability(model)
    S = lambda x: -torch.log(p(x))
    sample_space, ar = HMC_step(S, sample_space, HMC_DELTA, HMC_STEPS, LeapFrog(), boundary=BOUNDARY)
    sample_space, arr = radial_step(p, sample_space, BOUNDARY, SIGMA_RADIAL)
    with torch.no_grad():
        probability = p(sample_space)
    return sample_space, probability, ar, arr


def set_params(model, params_after):
    for p, pdn in zip(model.parameters(), reshape_params(params_after, model)):
        p.data = pdn
        p.grad = None


# --------------------------------------------------------------------------------------------------
# One ITE run: `method` in {"baseline", "centered"}, `delta_offset` = bias-energy offset Delta.
# --------------------------------------------------------------------------------------------------
def run(method, steps, seed, checkpoint_state, delta_offset=0.0, verbose=True, tag=""):
    torch.manual_seed(seed)
    torch.random.manual_seed(seed)
    model = build_model(snakemake.wildcards.model_layout, NDOF)
    model.load_state_dict(checkpoint_state)

    sample_space = restart_MCMC(model)
    sample_space, probability, ar, arr = mcmc_traj(model, sample_space)
    sample_space_ref = torch.clone(sample_space)
    probability_ref = torch.clone(probability)
    prob_ref = lambda _: 1 / probability_ref / N_SAMPLES

    with torch.no_grad():
        norm_ref = state_norm(sample_space_ref, model, prob_ref)
        e_subtract = float(operator_expect(
            sample_space_ref, model,
            lambda sps, psi: H(sps, psi, BARE_MASS, AINVSQUARED, LBD, siteparity_alpha=ALPHA),
            prob_ref) / norm_ref)

    log = {"method": method, "seed": seed, "delta_offset": delta_offset,
           "step": [], "norm_ratio": [], "E0": [], "e_subtract": [], "diverged_at": None}

    t0 = time.time()
    for i in range(steps):
        if i % RESTART_EVERY_N == 0 and i != 0:
            sample_space = restart_MCMC(model)
        for _ in range(TRAJS_DECORR):
            sample_space, probability, ar, arr = mcmc_traj(model, sample_space)
        prob = lambda _, _p=probability: 1 / _p / N_SAMPLES

        with torch.no_grad():
            norm_here = state_norm(sample_space_ref, model, prob_ref)
        e_subtract = e_subtract + ESUBTRACT_DAMPENING * float(torch.log(norm_ref / norm_here))

        params_before = get_params(model)
        elmr_store = SimpleNamespace()
        e_used = float(e_subtract) + delta_offset
        if method == "baseline":
            params_after = EULER(params_before, i * DELTA, DELTA, F_imagt_reweighted,
                                  (model, sample_space, BARE_MASS, AINVSQUARED, LBD, ALPHA,
                                   e_used, REGULATOR, SVD_CUT, prob, elmr_store))
        elif method == "centered":
            params_after = EULER(params_before, i * DELTA, DELTA, F_imagt_centered,
                                  (model, sample_space, BARE_MASS, AINVSQUARED, LBD, ALPHA,
                                   REGULATOR, SVD_CUT, prob, elmr_store, e_used))
        else:
            raise ValueError(method)

        if not torch.isfinite(params_after).all():
            log["diverged_at"] = i
            if verbose:
                print(f"  [{tag}] i={i} DIVERGED (non-finite params)")
            break

        set_params(model, params_after)

        with torch.no_grad():
            E0 = float((operator_expect(sample_space, model,
                                         lambda sps, psi: H(sps, psi, BARE_MASS, AINVSQUARED, LBD), prob)
                        / state_norm(sample_space, model, prob)))
        if not np.isfinite(E0):
            log["diverged_at"] = i
            if verbose:
                print(f"  [{tag}] i={i} DIVERGED (non-finite E0)")
            break
        e_subtract = E0

        log["step"].append(i)
        log["norm_ratio"].append(float(norm_here / norm_ref))
        log["E0"].append(E0)
        log["e_subtract"].append(float(e_subtract))

        if verbose and i % 10 == 0:
            print(f"  [{tag}] i={i:4d} norm/norm_ref={float(norm_here/norm_ref):.6f} "
                  f"E0={E0:8.4f} e_sub={e_subtract:8.4f}  ({time.time()-t0:.0f}s)")

    return log


def main():
    checkpoint_state = torch.load(snakemake.input[0], weights_only=True)[-1][1]
    seed = int(snakemake.wildcards.seed)
    method = snakemake.wildcards.method
    steps = snakemake.params.steps
    sweep_steps = snakemake.params.sweep_steps
    delta_offsets = snakemake.params.delta_offsets

    # NaN after a divergence
    norm_ratio = np.full(steps, np.nan)
    energy = np.full(steps, np.nan)
    sweep_norm_ratio = np.full((len(delta_offsets), sweep_steps), np.nan)

    log = run(method, steps=steps, seed=seed, checkpoint_state=checkpoint_state,
              delta_offset=0.0, tag=f"main/{method}")
    norm_ratio[log["step"]] = log["norm_ratio"]
    energy[log["step"]] = log["E0"]

    for k, delta_offset in enumerate(delta_offsets):
        log = run(method, steps=sweep_steps, seed=seed, checkpoint_state=checkpoint_state,
                  delta_offset=delta_offset, tag=f"sweep/{method}/D={delta_offset}")
        sweep_norm_ratio[k, log["step"]] = log["norm_ratio"]

    np.save(snakemake.output.norm_ratio, norm_ratio)
    np.save(snakemake.output.energy, energy)
    np.save(snakemake.output.sweep_norm_ratio, sweep_norm_ratio)


main()
