from __future__ import annotations
from pathlib import Path
from typing import Tuple
import math
import torch


class CaseIEquation:
    """Case I exact two-feature benchmark, d in {20,100}.

    PDE (alpha=1):
        u_t + 1/2 Delta u + 1/4 sum_i |u_ii| - h(t,x) = 0,
    with exact random-feature solution loaded from the public ZO4PDE artifact.

    The class exposes the subset-diagonal interface ``ffi`` used by the Shotgun code:
    if ``hdiag`` contains K sampled diagonal Hessian entries, then
        ffi = d/4 * mean(|hdiag|) - h_exact(t,x),
    which is unbiased for the coordinate sum under uniform coordinate sampling.
    """

    has_hessian_term = True
    has_gradient_term = False
    has_laplacian_term = False

    def __init__(self, w_path: str | Path, v_path: str | Path, T: float = 1.0, alpha: float = 1.0, d: int = 20):
        self.T = float(T)
        self.nx = int(d)
        self.d = int(d)
        self.nu = 1
        self._device = torch.device("cpu")
        self.alpha = torch.scalar_tensor(float(alpha))
        self.alpha_sqrt = torch.sqrt(self.alpha)
        self.w = self._load_tensor(w_path)
        self.v = self._load_tensor(v_path)
        if tuple(self.w.shape) != (2, 1+self.nx):
            raise ValueError(f"Expected official w shape (2,{1+self.nx}), got {tuple(self.w.shape)}")
        if tuple(self.v.shape) not in ((2, 1), (2,)):
            raise ValueError(f"Expected case I v shape (2,1) or (2,), got {tuple(self.v.shape)}")
        self.v = self.v.reshape(2, 1)

    @staticmethod
    def _load_tensor(path: str | Path) -> torch.Tensor:
        obj = torch.load(Path(path), map_location="cpu", weights_only=True)
        if not torch.is_tensor(obj):
            raise TypeError(f"Expected tensor in {path}, got {type(obj)}")
        return obj.detach().clone()

    def to(self, *, device):
        self._device = torch.device(device)
        self.alpha = self.alpha.to(device=self._device)
        self.alpha_sqrt = self.alpha_sqrt.to(device=self._device)
        self.w = self.w.to(device=self._device)
        self.v = self.v.to(device=self._device)
        return self

    @property
    def device(self):
        return self._device

    def cast_(self, dtype: torch.dtype):
        self.alpha = self.alpha.to(dtype=dtype)
        self.alpha_sqrt = self.alpha_sqrt.to(dtype=dtype)
        self.w = self.w.to(dtype=dtype)
        self.v = self.v.to(dtype=dtype)
        return self

    def _wv(self, x: torch.Tensor):
        return self.w.to(device=x.device, dtype=x.dtype), self.v.to(device=x.device, dtype=x.dtype)

    def _tx(self, t: torch.Tensor, x: torch.Tensor):
        if t.ndim == 1:
            t = t[:, None]
        return torch.cat([t.to(dtype=x.dtype, device=x.device), x], dim=1)

    def sample_x0(self, n: int):
        return torch.zeros(n, self.nx, device=self._device, dtype=self.w.dtype)

    def sample_x(self, t: torch.Tensor):
        return torch.sqrt(self.alpha.to(dtype=t.dtype, device=t.device) * t) * torch.randn(
            t.shape[0], self.nx, device=t.device, dtype=t.dtype
        )

    def sample_x_ts(self, t: torch.Tensor, s: torch.Tensor, x: torch.Tensor, return_dW=False):
        dW = torch.randn_like(x)
        xn = x + torch.sqrt((s - t) * self.alpha.to(dtype=x.dtype, device=x.device)) * dW
        return (xn, dW) if return_dW else xn

    def exact_solution(self, t: torch.Tensor, x: torch.Tensor):
        w, v = self._wv(x)
        return torch.sin(self._tx(t, x) @ w.t()) @ v

    def g(self, x: torch.Tensor):
        t = torch.full((x.shape[0], 1), self.T, device=x.device, dtype=x.dtype)
        return self.exact_solution(t, x)

    def u_t(self, t: torch.Tensor, x: torch.Tensor):
        w, v = self._wv(x)
        return torch.cos(self._tx(t, x) @ w.t()) @ (v * w[:, 0:1])

    def u_x(self, t: torch.Tensor, x: torch.Tensor):
        w, v = self._wv(x)
        return torch.cos(self._tx(t, x) @ w.t()) @ (v * w[:, 1:])

    def u_hessian(self, t: torch.Tensor, x: torch.Tensor):
        w, v = self._wv(x)
        z = self._tx(t, x) @ w.t()
        outer = w[:, 1:].unsqueeze(2) * w[:, 1:].unsqueeze(1)
        weighted = v.unsqueeze(-1) * outer
        return torch.einsum("bm,mij->bij", -torch.sin(z), weighted)

    def exact_hessian_diag(self, t: torch.Tensor, x: torch.Tensor):
        w, v = self._wv(x)
        z = self._tx(t, x) @ w.t()
        # diag Hessian: -sum_m v_m sin(z_m) w_{m,i}^2
        return (-torch.sin(z)) @ (v * (w[:, 1:] ** 2))

    def laplacian(self, t: torch.Tensor, x: torch.Tensor):
        w, v = self._wv(x)
        z = self._tx(t, x) @ w.t()
        return -torch.sin(z) @ (v * torch.sum(w[:, 1:] ** 2, dim=1, keepdim=True))

    def exact_source_h(self, t: torch.Tensor, x: torch.Tensor):
        diag = self.exact_hessian_diag(t, x)
        return self.u_t(t, x) + 0.5 * self.laplacian(t, x) + 0.25 * torch.sum(torch.abs(diag), dim=1, keepdim=True)

    def ffi(self, t: torch.Tensor, x: torch.Tensor, y: torch.Tensor, hdiag: torch.Tensor):
        # hdiag may be the full d-vector or uniformly sampled diagonal entries.
        sampled_nonlinear = 0.25 * self.nx * torch.mean(torch.abs(hdiag), dim=1, keepdim=True)
        return sampled_nonlinear - self.exact_source_h(t, x)

    def exact_derivatives(self, t: torch.Tensor, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.exact_solution(t, x), self.u_x(t, x), self.u_hessian(t, x)


# The mathematical case is identical across dimensions; only the fixed feature tensors differ.
