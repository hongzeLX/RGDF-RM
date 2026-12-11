from __future__ import annotations
from dataclasses import dataclass
import math
import torch

BASE_COORD_BLOCK = 64

@dataclass
class ZOResidualInfo:
    residual: torch.Tensor
    linear_estimator: torch.Tensor
    nonlinear_term: torch.Tensor
    u: torch.Tensor
    sampled_coords: torch.Tensor
    fd_diag: torch.Tensor


def _sample_one_subset(batch:int, d:int, k:int, device, generator=None)->torch.Tensor:
    if not (1 <= k <= d):
        raise ValueError(f"subset size must be in [1,d], got k={k}, d={d}")
    if k == d:
        return torch.arange(d,device=device).view(1,d).expand(batch,d)
    r=torch.rand((batch,d),device=device,generator=generator)
    return torch.topk(r,k=k,dim=1,largest=False,sorted=False).indices


def coordinate_block_size(d:int)->int:
    # v7 used blocks of 64 in d=100.  For d=20 the natural faithful extension is
    # min(64,d)=20, so K=128 consists of six full 20-coordinate blocks plus an
    # independent 8-coordinate block. Repeated full blocks are deterministic but
    # preserve the same "K total coordinate draws" semantics across dimensions.
    return min(BASE_COORD_BLOCK, int(d))


def sample_coordinate_draws(batch:int,d:int,k_total:int,device,generator=None)->torch.Tensor:
    if k_total <= 0: raise ValueError(k_total)
    block = coordinate_block_size(d)
    chunks=[]; remaining=int(k_total)
    while remaining>0:
        kk=min(block,remaining)
        chunks.append(_sample_one_subset(batch,d,kk,device,generator))
        remaining-=kk
    return torch.cat(chunks,dim=1)


def coordinate_fd_diag(model,t,x,eps:float,k_coords:int,generator=None,coord_idx=None):
    B,d=x.shape
    if coord_idx is None:
        coord_idx=sample_coordinate_draws(B,d,k_coords,x.device,generator)
    if coord_idx.shape != (B,k_coords):
        raise ValueError(f"coord_idx shape {coord_idx.shape}, expected {(B,k_coords)}")
    xp=x.detach()[:,None,:].expand(B,k_coords,d).clone()
    xm=x.detach()[:,None,:].expand(B,k_coords,d).clone()
    delta=torch.full((B,k_coords,1),float(eps),device=x.device,dtype=x.dtype)
    idx3=coord_idx[...,None]
    xp.scatter_add_(2,idx3,delta); xm.scatter_add_(2,idx3,-delta)
    tt=t.detach()[:,None,:].expand(B,k_coords,1)
    up=model(torch.cat([tt.reshape(B*k_coords,1),xp.reshape(B*k_coords,d)],dim=-1)).reshape(B,k_coords,1)
    um=model(torch.cat([tt.reshape(B*k_coords,1),xm.reshape(B*k_coords,d)],dim=-1)).reshape(B,k_coords,1)
    return up,um,coord_idx


def linear_shotgun(model,t,x,u0,dt_local:float,m_local:int,alpha:float,generator=None):
    B,d=x.shape
    xi=torch.randn((B,m_local,d),device=x.device,dtype=x.dtype,generator=generator)
    diffusion=math.sqrt(alpha*dt_local)*xi
    xp=x.detach()[:,None,:]+diffusion; xm=x.detach()[:,None,:]-diffusion
    tp=(t.detach()+dt_local)[:,None,:].expand(B,m_local,1)
    up=model(torch.cat([tp.reshape(B*m_local,1),xp.reshape(B*m_local,d)],dim=-1)).reshape(B,m_local,1)
    um=model(torch.cat([tp.reshape(B*m_local,1),xm.reshape(B*m_local,d)],dim=-1)).reshape(B,m_local,1)
    return (0.5*up.mean(dim=1)+0.5*um.mean(dim=1)-u0)/dt_local


def zo_residual_branch(model,equation,t,x,dt_local,m_local,eps,k_coords,generator=None,u0=None):
    if not getattr(equation,'has_hessian_term',False):
        raise ValueError('Only the fully nonlinear Hessian benchmark is supported')
    if u0 is None:
        u0=model(torch.cat([t,x],dim=-1))
    up_fd,um_fd,idx=coordinate_fd_diag(model,t,x,eps,k_coords,generator=generator)
    fd_diag=((up_fd-2.0*u0[:,None,:]+um_fd)/(float(eps)**2)).squeeze(-1)
    nonlinear=equation.ffi(t.detach(),x.detach(),u0,fd_diag)
    alpha=float(equation.alpha.detach().cpu()) if torch.is_tensor(equation.alpha) else float(equation.alpha)
    linear=linear_shotgun(model,t,x,u0,dt_local,m_local,alpha,generator=generator)
    return ZOResidualInfo(linear+nonlinear,linear,nonlinear,u0,idx,fd_diag)


def zo_cross_full_loss(model,equation,t,x,dt_local,m_branch,eps,k_branch,generator_a=None,generator_b=None):
    """Two conditionally independent, full-budget Cross-Shot branches."""
    u0=model(torch.cat([t,x],dim=-1))
    A=zo_residual_branch(model,equation,t,x,dt_local,m_branch,eps,k_branch,generator_a,u0)
    B=zo_residual_branch(model,equation,t,x,dt_local,m_branch,eps,k_branch,generator_b,u0)
    pseudo=torch.mean(A.residual.detach()*B.residual + B.residual.detach()*A.residual)
    return pseudo,{
        'A':A,'B':B,
        'cross_product':torch.mean(A.residual.detach()*B.residual.detach()),
        'sq_mean':0.5*torch.mean(A.residual.detach()**2+B.residual.detach()**2),
        'm_branch':int(m_branch),'k_branch':int(k_branch),
    }
