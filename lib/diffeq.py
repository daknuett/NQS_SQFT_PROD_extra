from model import get_M, reshape_params
from physics import H
from util import get_svd_inverse_cut
import torch


def F_imagt(t, y, model, sample_space, bare_mass, ainvsquared, lbd, alpha, E_subtract, regulator, svd_cut, elmr_store, momentum_alpha=0.0, momentum_k=0):
    for pi, yi in zip(model.parameters(), reshape_params(y, model)):
        pi.data = yi
        pi.grad = None

    M_R = get_M(sample_space, model)
    with torch.no_grad():
        E_L_R = H(sample_space, model, bare_mass, ainvsquared, lbd, E_subtract=E_subtract, siteparity_alpha=alpha, momentum_alpha=momentum_alpha, momentum_k=momentum_k).flatten()

    S_R = M_R.adjoint() @ M_R

    S_R_regulated = S_R + torch.eye(S_R.shape[0]) * regulator

    S_R_inv = get_svd_inverse_cut(S_R_regulated, threshold=svd_cut)

    rhs_R = -M_R.adjoint() @ E_L_R
    sol_R = S_R_inv @ rhs_R
    elmr_store.M_R = M_R
    elmr_store.E_L_R = E_L_R

    return sol_R


def F_imagt_reweighted(t, y, model, sample_space, bare_mass, ainvsquared, lbd, alpha, E_subtract, regulator, svd_cut, reweighting_prob, elmr_store, momentum_alpha=0.0, momentum_k=0, el_clip=0.0):
    # Born-sampling reweighted RHS: the main ITE samples p_born = |psi|^2, so M / E_L are
    # reweighted by sqrt(p) (vs. F_imagt, which assumes the |H psi|^2 sampling of the initial ITE).
    for pi, yi in zip(model.parameters(), reshape_params(y, model)):
        pi.data = yi
        pi.grad = None

    p = reweighting_prob(sample_space)

    M_R = get_M(sample_space, model)
    with torch.no_grad():
        E_L_R = H(sample_space, model, bare_mass, ainvsquared, lbd, E_subtract=E_subtract, siteparity_alpha=alpha, momentum_alpha=momentum_alpha, momentum_k=momentum_k).flatten()

    sqrt_p = torch.sqrt(p)
    M_R = torch.einsum("ij,i->ij", M_R, sqrt_p)
    E_L_R = E_L_R * sqrt_p

    # Optional Umrigar-style local-energy clipping (el_clip=0.0 -> off, the default, so every
    # existing caller is bit-identical). E_L_R,i is the local energy of walker i up to a sign and
    # 1/sqrt(N); it enters the normal equations QUADRATICALLY, so a single walker landing near a
    # node of psi (where E_loc = H psi / psi diverges) can dominate the fit outright and send
    # |sol| to ~40x its usual size, which an explicit Euler step turns into a destroyed state.
    # Capping |E_L| at el_clip * median(|E_L|), sign preserved, removes that failure mode.
    if el_clip > 0:
        cap = el_clip * torch.abs(E_L_R).median()
        E_L_R = torch.clamp(E_L_R, min=-cap, max=cap)

    S_R = M_R.adjoint() @ M_R
    S_R_regulated = S_R + torch.eye(S_R.shape[0]) * regulator
    S_R_inv = get_svd_inverse_cut(S_R_regulated, threshold=svd_cut)

    rhs_R = -M_R.adjoint() @ E_L_R
    sol_R = S_R_inv @ rhs_R
    elmr_store.M_R = M_R
    elmr_store.E_L_R = E_L_R

    return sol_R
