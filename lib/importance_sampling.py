import torch
import numpy as np


def continue_bounded_importance_sample_with_radial(probability, sample, boundary, proposal_sigma, radial_proposal_sigma, ndecorr):
    def prob(x):
        with torch.no_grad():
            raw_prob = probability(x).squeeze()
        raw_prob[torch.where( torch.sqrt((x**2).sum(axis=-1)) > boundary)] = 0
        return raw_prob

    if ndecorr < 1:
        raise ValueError("ndecorr must be at least 1 but is recommended to be considerably bigger to equilibrate")

    p_old = prob(sample)
    n_samples = sample.shape[0]
    acceptance_rate = np.zeros(2*ndecorr)

    for k in range(ndecorr):
        # Do a radial update first
        gamma = torch.randn_like(sample) * radial_proposal_sigma
        gamma[:, 1:] = gamma[:, :1]
        update = torch.exp(gamma)
        updated_sample = sample * update 

        p = prob(updated_sample)
        accept_p = torch.rand(n_samples).to(torch.double)

        alpha = p / p_old * torch.exp(sample[0].numel() * gamma[:,0])

        sample[torch.where(alpha >= accept_p)] = updated_sample[torch.where(alpha >= accept_p)]
        acceptance_rate[2*k] = np.mean((alpha >= accept_p).numpy())
        p_old = prob(sample)
        
        
        # Now a random walk MCMC
        update = torch.randn_like(sample) * proposal_sigma
        updated_sample = sample + update

        p = prob(updated_sample)
        accept_p = torch.rand(n_samples).to(torch.double)
        update[torch.where(p / p_old < accept_p)] = 0
        acceptance_rate[2*k + 1] = np.mean((p / p_old >= accept_p).numpy())

        sample += update
        p_old = prob(sample)
    return sample, p_old, acceptance_rate


def continue_bounded_importance_sample_radial(probability, sample, boundary, radial_proposal_sigma, ndecorr):
    def prob(x):
        with torch.no_grad():
            raw_prob = probability(x).squeeze()
        raw_prob[torch.where( torch.sqrt((x**2).sum(axis=-1)) > boundary)] = 0
        return raw_prob

    if ndecorr < 1:
        raise ValueError("ndecorr must be at least 1 but is recommended to be considerably bigger to equilibrate")

    p_old = prob(sample)
    n_samples = sample.shape[0]
    acceptance_rate = np.zeros(ndecorr)

    for k in range(ndecorr):
        # Do a radial update
        gamma = torch.randn_like(sample) * radial_proposal_sigma
        gamma[:, 1:] = gamma[:, :1]
        update = torch.exp(gamma)
        updated_sample = sample * update 

        p = prob(updated_sample)
        accept_p = torch.rand(n_samples).to(torch.double)

        alpha = p / p_old * torch.exp(sample[0].numel() * gamma[:,0])

        sample[torch.where(alpha >= accept_p)] = updated_sample[torch.where(alpha >= accept_p)]
        acceptance_rate[k] = np.mean((alpha >= accept_p).numpy())
        p_old = prob(sample)

    return sample, p_old, acceptance_rate


def radial_step(probability, sample, boundary, radial_proposal_sigma):
    def prob(x):
        with torch.no_grad():
            raw_prob = probability(x).squeeze()
        raw_prob[torch.where( torch.sqrt((x**2).sum(axis=-1)) > boundary)] = 0
        return raw_prob

    p_old = prob(sample)
    n_samples = sample.shape[0]

    gamma = torch.randn_like(sample) * radial_proposal_sigma
    gamma[:, 1:] = gamma[:, :1]
    update = torch.exp(gamma)
    updated_sample = sample * update 

    p = prob(updated_sample)
    accept_p = torch.rand(n_samples).to(torch.double)

    alpha = p / p_old * torch.exp(sample[0].numel() * gamma[:,0])

    sample[torch.where(alpha >= accept_p)] = updated_sample[torch.where(alpha >= accept_p)]
    acceptance_rate = np.mean((alpha >= accept_p).numpy())

    return sample, acceptance_rate


def HMC_step(S, X_current, eps, n_steps, integrator, boundary=None):
    X_current = X_current.detach()
    X_current.requires_grad = False
    P_current = torch.randn_like(X_current)
    H_before = .5 * (P_current**2).sum(dim=1) + S(X_current)
    X_before = torch.clone(X_current)
    
    def F_hmc(y):
        y_agrad = torch.clone(y)
        y_agrad.requires_grad = True
        y_agrad.grad = None
        Sy = S(y_agrad)
        Sy.sum().backward()
        return -y_agrad.grad

    for _ in range(n_steps):
        X_current, P_current = integrator(X_current, P_current, eps, F_hmc, ())

    H_after = .5 * (P_current**2).sum(dim=1) + S(X_current)
    accept_probability = torch.minimum(
        torch.ones_like(H_before),
        torch.exp(-(H_after - H_before))
    )

    if boundary is not None:
        accept_probability[torch.where( torch.sqrt((X_current**2).sum(axis=-1)) > boundary)] = 0

    accept = accept_probability > torch.rand_like(accept_probability)
    X_current[~accept] = X_before[~accept]
    return X_current, torch.mean(accept.to(torch.float)).item()


def continue_bounded_importance_sample(probability, sample, boundary, proposal_sigma, ndecorr):
    def prob(x):
        with torch.no_grad():
            raw_prob = probability(x).squeeze()
        raw_prob[torch.where( torch.sqrt((x**2).sum(axis=-1)) > boundary)] = 0
        return raw_prob

    if ndecorr < 1:
        raise ValueError("ndecorr must be at least 1 but is recommended to be considerably bigger to equilibrate")

    p_old = prob(sample)
    n_samples = sample.shape[0]
    acceptance_rate = np.zeros(ndecorr)

    for k in range(ndecorr):
        update = torch.randn_like(sample) * proposal_sigma
        updated_sample = sample + update

        p = prob(updated_sample)
        accept_p = torch.rand(n_samples).to(torch.double)
        update[torch.where(p / p_old < accept_p)] = 0
        acceptance_rate[k] = np.mean((p / p_old >= accept_p).numpy())

        sample += update
        p_old = prob(sample)
    return sample, p_old, acceptance_rate
