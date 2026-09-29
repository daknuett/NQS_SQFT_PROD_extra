import math

import torch
import numpy as np


import torch.nn.functional as F


class ConvModelRe(torch.nn.Module):
    def __init__(self, ndof, nlayer_broad, broad_width,
                 nl=torch.tanh, residual=True, kernel_size=3):
        super().__init__()
        self.residual = residual
        self.nl = nl
        self.kernel_size = kernel_size

        n_deep = nlayer_broad - 2
        if n_deep < 0:
            raise ValueError("need at least 2 broad layers")

        # Note: set padding=0 because we’ll handle circular padding manually
        first_conv = torch.nn.Conv1d(1, broad_width, kernel_size=kernel_size, padding=0, dtype=torch.double)
        last_conv  = torch.nn.Conv1d(broad_width, 1, kernel_size=kernel_size, padding=0, dtype=torch.double)

        self.deep_layers = torch.nn.ModuleList(
            [first_conv]
            + [torch.nn.Conv1d(broad_width, broad_width, kernel_size=kernel_size, padding=0, dtype=torch.double)
               for _ in range(n_deep)]
            + [last_conv]
        )
        self.final_linear = torch.nn.Linear(ndof, 1, dtype=torch.double)

    def periodic_pad(self, x):
        pad = self.kernel_size // 2
        return F.pad(x, (pad, pad), mode="circular")

    def forward(self, features):
        x = features.unsqueeze(1)

        x = self.nl(self.deep_layers[0](self.periodic_pad(x)))
        for dl in self.deep_layers[1:-1]:
            if self.residual:
                x = self.nl(dl(self.periodic_pad(x))) + x
            else:
                x = self.nl(dl(self.periodic_pad(x)))
        x = self.nl(self.deep_layers[-1](self.periodic_pad(x)))
        x = self.final_linear(x.squeeze())
        return x

class ModelConvP(torch.nn.Module):
    def __init__(self, ndof, nlayer_broad, broad_width, nl=torch.tanh, residual=True, kernel_size=3):
        super().__init__()
        self.mr = ConvModelRe(ndof, nlayer_broad, broad_width, nl=nl, residual=residual, kernel_size=kernel_size)
    
    def forward(self, features):
        x = self.mr(features)
        return torch.exp(x).squeeze()

class ModelConvR(torch.nn.Module):
    def __init__(self, ndof, nlayer_broad, broad_width, nl=torch.tanh, residual=True, kernel_size=3):
        super().__init__()
        self.magn = ConvModelRe(ndof, nlayer_broad, broad_width, nl=nl, residual=residual, kernel_size=kernel_size)
        self.phase = ConvModelRe(ndof, nlayer_broad, broad_width, nl=nl, residual=residual, kernel_size=kernel_size)
    
    def forward(self, features):
        x = self.magn(features)
        y = self.phase(features)
        return (torch.exp(x) * torch.cos(y)).squeeze()


class ModelConvREnv(torch.nn.Module):
    def __init__(self, ndof, nlayer_broad, broad_width, nl=torch.tanh, residual=True,
                 kernel_size=3, envelope=0.1):
        super().__init__()
        self.magn = ConvModelRe(ndof, nlayer_broad, broad_width, nl=nl, residual=residual,
                                kernel_size=kernel_size)
        self.phase = ConvModelRe(ndof, nlayer_broad, broad_width, nl=nl, residual=residual,
                                 kernel_size=kernel_size)
        self.has_envelope = envelope is not None
        if self.has_envelope:
            self.a_env = torch.nn.Parameter(
                torch.tensor([math.log(math.expm1(float(envelope)))], dtype=torch.double))

    def alpha_env(self):
        return F.softplus(self.a_env) if self.has_envelope else None

    def log_magn(self, features):
        m = self.magn(features)
        if not self.has_envelope:
            return m
        return m - self.alpha_env() * (features ** 2).sum(dim=-1).reshape(m.shape)

    def forward(self, features):
        return (torch.exp(self.log_magn(features))
                * torch.cos(self.phase(features))).squeeze()


def get_M(sample_space, model, proj=lambda x: x):
    M = torch.zeros(sample_space.shape[0], get_n_params(model, proj), dtype=sample_space.dtype)
    for i, ni in enumerate(sample_space):
        for p in model.parameters():
            p.grad = None
        npsi = proj(model(torch.stack([ni])))
        npsi.backward()
        M[i,:] = get_grad(model, proj)

    return M

def get_n_params(model, proj=lambda x:x):
    return sum(np.prod(pi.shape) for pi in proj(model).parameters())
    
def get_param_shapes(model, proj=lambda x:x):
    return [p.shape for p in proj(model).parameters()]

def get_param_offsets(model, proj=lambda x:x):
    return np.concatenate([np.array([0]), np.cumsum(np.array([np.prod(pi.shape) for pi in proj(model).parameters()]))])

def get_grad(model, proj=lambda x:x):
    return torch.concat([p.grad.flatten().detach().clone() for p in proj(model).parameters()])

def get_params(model, proj=lambda x:x):
    return torch.concat([p.data.flatten().detach().clone() for p in proj(model).parameters()])

def reshape_params(params_flat, model, proj=lambda x: x):
    param_shapes = get_param_shapes(model, proj=proj)
    param_offsets = get_param_offsets(model, proj=proj)
    res = []
    for i, si in enumerate(param_shapes):
        pslice = params_flat[param_offsets[i]: param_offsets[i+1]]
        res.append(pslice.reshape(si))
    return res


def update_params(model, thetadot, h, proj=lambda x:x):
    params_reshaped = reshape_params(thetadot, model, proj=proj)
    for pi, dpi in zip(proj(model).parameters(), params_reshaped):
        pi.data += h * dpi


# E: Explicit envelope exp(- alpha \sum_i phi_i^2)
MODEL_MODIFIERS = ("E",)


def decode_model_string(model_descr: str):
    """"C8R4" -> (("convolution", "R", ""), (8, 4));  "C8R4E" -> (("convolution", "R", "E"), (8, 4)).

    The grammar is C<deep><codomain><broad>[<modifier>]:
      C           convolutional architecture (the only supported type)
      <deep>      nlayer_broad, the number of broad conv layers
      <codomain>  P = positive (exp), R = real (exp * cos)
      <broad>     broad_width, the channel count
      <modifier>  optional ansatz modifier, see MODEL_MODIFIERS
    """
    if model_descr.startswith("C"):
        model_type = "convolution"
    else:
        raise ValueError("model type must be 'C'")

    model_modifier = ""
    for m in MODEL_MODIFIERS:
        if model_descr.endswith(m):
            model_modifier = m
            model_descr = model_descr[:-len(m)]
            break

    if model_type == "convolution":
        if "P" in model_descr:
            model_codomain = "P"
        elif "R" in model_descr:
            model_codomain = "R"
        else:
            raise ValueError("expected model description to contain 'P' or 'R'")
        deep, broad = model_descr[1:].split(model_codomain)

    deep = int(deep)
    broad = int(broad)
    return (model_type, model_codomain, model_modifier), (deep, broad)


model_class_dict = {
        ("convolution", "P", ""): ModelConvP
        , ("convolution", "R", ""): ModelConvR
        , ("convolution", "R", "E"): ModelConvREnv
}


def build_model(model_layout, ndof, activation="tanh", envelope=0.1):
    model_description, layout = decode_model_string(model_layout)
    model_class = model_class_dict[model_description]

    kwargs = {"nl": getattr(torch.nn.functional, activation)}
    if model_description[2] == "E":
        kwargs["envelope"] = envelope
    return model_class(ndof, *layout, **kwargs)


class OrthoModel(torch.nn.Module):
    """A tower of N states Psi_i = phi_i + sum_{j<i} alpha_ij Psi_j, one plain model phi_i each.

    Only the highest state Psi_{N-1} is evolved; the lower ones are frozen. `gram_schmidt` sets the
    coefficients alpha so every Psi_i is orthogonal to the states below it under a given measure.
    """

    def __init__(self, N, alpha, models):
        super().__init__()
        self.N = N
        self.alpha = alpha
        self.models = models

    @classmethod
    def new(cls, N, model_factory, *args, **kwargs):
        alpha = torch.nn.Buffer(torch.zeros(N, N, dtype=torch.double))
        models = torch.nn.ModuleList([model_factory(*args, **kwargs) for _ in range(N)])
        return cls(N, alpha, models)

    def forward(self, features):
        # Evaluate each phi once; only the highest state keeps gradients.
        with torch.no_grad():
            phi_of_x = [mi(features) for mi in self.models[:-1]]
        phi_of_x.append(self.models[-1](features))

        psi_of_x = []
        for i in range(self.N):
            psi_i_x = phi_of_x[i] + sum(self.alpha[i, j] * psi_j_x for j, psi_j_x in enumerate(psi_of_x))
            psi_of_x.append(psi_i_x)
        return psi_of_x[-1]

    def forward_with_full_autograd(self, features):
        # As forward(), but gradients flow through every state -- for the HMC force, which needs
        # the alpha * d(psi_lower)/dx terms.
        phi_of_x = [mi(features) for mi in self.models]
        psi_of_x = []
        for i in range(self.N):
            psi_i_x = phi_of_x[i] + sum(self.alpha[i, j] * psi_j_x for j, psi_j_x in enumerate(psi_of_x))
            psi_of_x.append(psi_i_x)
        return psi_of_x[-1]

    def parameters(self):
        return self.models[-1].parameters()

    def submodels(self):
        for i in range(1, self.N):
            yield OrthoModel(i, self.alpha[:i, :i], self.models[:i])

    def gram_schmidt(self, sample_space, p, sm_is_ortho=False):
        if self.N == 1:
            return
        with torch.no_grad():
            phi_of_x = [mi(sample_space) for mi in self.models]
            self._gram_schmidt(p(sample_space), phi_of_x, sm_is_ortho=sm_is_ortho)

    def _gram_schmidt(self, p, phi_of_x, sm_is_ortho=False):
        self.alpha[self.N - 1, self.N - 1] = 1.0
        if self.N == 1:
            return self.alpha

        if not sm_is_ortho:
            for i, sm in enumerate(self.submodels()):
                self.alpha[:i + 1, :i + 1] = sm._gram_schmidt(p, phi_of_x[:i + 1], sm_is_ortho=True)

        psi_of_x = []
        for i in range(self.N - 1):
            psi_i_x = phi_of_x[i] + sum(self.alpha[i, j] * psi_j_x for j, psi_j_x in enumerate(psi_of_x))
            psi_of_x.append(psi_i_x)

        for i in range(self.N - 1):
            self.alpha[self.N - 1, i] = -((phi_of_x[-1].conj().squeeze() * p * psi_of_x[i].squeeze()).sum()
                                          / (psi_of_x[i].conj().squeeze() * p * psi_of_x[i].squeeze()).sum())
        return self.alpha
