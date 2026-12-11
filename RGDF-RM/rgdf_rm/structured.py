"""Deterministic, fully specified B1/B2/B3 manufactured fully nonlinear PDEs.

u_t + 0.5 Delta u + F_k(D^2u) - h_k(t,x) = 0,  T=1.
Reference Brownian diffusion is exactly I_d for all three problems.

NO oracle values may be used as supervised training labels; they enter the
manufactured known source and hard terminal data only.
"""
from __future__ import annotations
import hashlib
import json
import math
from dataclasses import dataclass
import torch

VERSION='20261022_b1b2b3_frozen_v1'
CASES=('B1','B2','B3')


def _json_hash(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class CaseSpec:
    case: str
    d: int
    r: int=4
    gamma: float=.25
    T: float=1.
    lam: float=.3
    b: float=.75
    version: str=VERSION
    def __post_init__(self):
        if self.case not in CASES: raise ValueError('invalid case')
        if self.d < 4 or not 1<=self.r<self.d: raise ValueError('need d>=4 and 1<=r<d')
        if self.case=='B3' and self.r!=4: raise ValueError('B3 is pre-registered for r=4')
        if not 0<=self.gamma<.5: raise ValueError('uniformly parabolic gamma in [0,.5)')
        if self.T != 1. or self.lam != .3 or self.b != .75 or self.version!=VERSION:
            raise ValueError('registered problem geometry or oracle has been altered')
    def canonical(self):
        return {k:getattr(self,k) for k in ('case','d','r','gamma','T','lam','b','version')}
    def fingerprint(self):return _json_hash(self.canonical())


class StructuredPDE:
    """Common problem with exact oracle; matches ScalarNet's g/exact_solution API."""
    has_hessian_term=True
    def __init__(self,spec:CaseSpec,device='cpu',dtype=torch.float32):
        self.spec=spec
        self.nx=self.d=spec.d;self.r=spec.r;self.T=spec.T;self.gamma=spec.gamma
        self.tag=f'{spec.case}_d{spec.d}_r{spec.r}_{spec.version}'
        self.parameter_sha256=spec.fingerprint()
        self.reference_diffusion=1.
        self.alpha=torch.tensor(1.,dtype=dtype,device=device)
        i=torch.arange(1,self.d+1,dtype=torch.float64)
        j=torch.arange(1,self.r+1,dtype=torch.float64)
        self.directions=(math.sqrt(2/self.d)*torch.cos(math.pi*j[:,None]*(i[None,:]-.5)/self.d)).to(device,dtype)
        self.omega=(1+.2*torch.cos(2*math.pi*i/self.d)).to(device,dtype)
        self.k=(1.1+.17*j).to(device,dtype)
        self.phi=(2*math.pi*torch.remainder(i*math.sqrt(2.),1.)).to(device,dtype)
        self.psi=(2*math.pi*torch.remainder(j*math.sqrt(3.),1.)).to(device,dtype)
        ss=torch.tensor([[1,1,-1,-1],[-1,1,1,-1],[1,-1,-1,1]],dtype=dtype,device=device)
        zz=torch.tensor([[1,-1,1,-1],[-1,-1,1,1],[-1,1,-1,1]],dtype=dtype,device=device)
        self.beta=(self.gamma/2.5)*(ss[:,None,:]+zz[None,:,:]+.5*ss[:,None,:]*zz[None,:,:])
    def _phase(self,t,x):
        if not torch.is_tensor(t):t=x.new_full((len(x),1),float(t))
        if t.ndim==0:t=t.expand(len(x),1)
        if t.ndim==1:t=t[:,None]
        return (torch.exp(self.spec.lam*(t-self.T)),
                x*self.omega.to(x)+self.phi.to(x),
                (x@self.directions.to(x).T)*self.k.to(x)+self.psi.to(x))
    def exact_solution(self,t,x):
        e,th,zz=self._phase(t,x)
        return e*(torch.cos(th).sum(1,keepdim=True)/math.sqrt(self.d)+
                  (self.spec.b/math.sqrt(self.r))*(torch.cos(zz)/self.k.square()).sum(1,keepdim=True))
    def g(self,x):return self.exact_solution(self.T,x)
    def u_t(self,t,x):return self.spec.lam*self.exact_solution(t,x)
    def u_x(self,t,x):
        e,th,zz=self._phase(t,x)
        return -e*((self.omega.to(x)*torch.sin(th))/math.sqrt(self.d)+
                   (self.spec.b/math.sqrt(self.r))*(torch.sin(zz)/self.k.to(x))@self.directions.to(x))
    def exact_hessian_diag(self,t,x):
        e,th,zz=self._phase(t,x)
        return -e*((self.omega.to(x).square()*torch.cos(th))/math.sqrt(self.d)+
                   (self.spec.b/math.sqrt(self.r))*torch.cos(zz)@self.directions.to(x).square())
    def u_hessian(self,t,x):
        e,th,zz=self._phase(t,x)
        a=torch.diag_embed(self.omega.to(x).square()*torch.cos(th)/math.sqrt(self.d))
        b=torch.einsum('br,ri,rj->bij',torch.cos(zz),self.directions.to(x),self.directions.to(x))*(self.spec.b/math.sqrt(self.r))
        return -e[:,:,None]*(a+b)
    def laplacian(self,t,x):return self.exact_hessian_diag(t,x).sum(1,keepdim=True)
    def directional_curvatures_exact(self,t,x):
        e,th,zz=self._phase(t,x)
        base=(torch.cos(th)*self.omega.to(x).square())@self.directions.to(x).square().T/math.sqrt(self.d)
        return -e*(base+(self.spec.b/math.sqrt(self.r))*torch.cos(zz))
    def nonlinear(self,q):
        if q.ndim!=2 or q.shape[1]!=self.r:raise ValueError(f'Expected (batch,{self.r}) directions, received {q.shape}')
        if self.spec.case=='B1':return self.gamma*q.abs().sum(1,keepdim=True)
        if self.spec.case=='B2':return self.gamma*q.abs().amax(1,keepdim=True)
        payoff=(q[:,None,None,:]*self.beta.to(q)[None,:,:,:]).sum(-1)
        return payoff.min(dim=2).values.max(dim=1).values[:,None]
    def exact_source_h(self,t,x):
        # The known manufactured source is not a supervised label. Detach to
        # guarantee that gradients do not incorrectly flow through its oracle.
        t=t.detach() if torch.is_tensor(t) else t
        x=x.detach()
        with torch.no_grad():
            return self.u_t(t,x)+.5*self.laplacian(t,x)+self.nonlinear(self.directional_curvatures_exact(t,x))
    def ffi(self,t,x,y,q):
        # The interface is parallel to archived paper_suite.equations SineEquation.ffi.
        return self.nonlinear(q)-self.exact_source_h(t,x)
    def exact_derivatives(self,t,x):return self.exact_solution(t,x),self.u_x(t,x),self.u_hessian(t,x)
    def control_indices(self,q):
        if self.spec.case=='B1':return None
        if self.spec.case=='B2':return q.abs().argmax(1)
        payoff=(q[:,None,None,:]*self.beta.to(q)[None,:,:,:]).sum(-1)
        worst_b=payoff.argmin(2)
        best_a=payoff.min(2).values.argmax(1)
        best_b=worst_b[torch.arange(len(q),device=q.device),best_a]
        return torch.stack([best_a,best_b],1)


def build(case,d=100,r=4,gamma=.25,device='cpu',dtype=torch.float32):
    return StructuredPDE(CaseSpec(case,d,r,gamma),device,dtype)
