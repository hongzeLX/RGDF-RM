"""Nominal 1e-3 finite-difference time derivative for manuscript strong-residual reporting."""
from __future__ import annotations
import torch

def time_derivative(model,t,x,step=0.001,T=1.0):
 # At interior states use central differences; at temporal boundaries use one-sided differences.
 # Supports batched inputs and retains no spatial second-order AD in training.
 with torch.no_grad():
  td=t.to(dtype=x.dtype,device=x.device)
  h=float(step)
  tp=torch.where(td>float(T)-h,td,td+h)
  tm=torch.where(td<h,td,td-h)
  yp=model(torch.cat((tp,x),1))
  ym=model(torch.cat((tm,x),1))
  d=(tp-tm)
  return (yp-ym)/d
