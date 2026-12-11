"""Independent Case I post-training AD measurements on the frozen common test bank.

The Hessian is differentiated only in evaluation, never in RGDF--RM training.
"""
from __future__ import annotations
import math
from pathlib import Path
import torch
import numpy as np
from .data import build_case_i,sha256
from .time_fd import time_derivative

def ratio(p,r):
 return float(torch.linalg.vector_norm((p-r).double())/torch.linalg.vector_norm(r.double()).clamp_min(1e-14))

def evaluate_model(model,eq,bank_path,device,hess_block=2,limit=None):
 with np.load(bank_path,allow_pickle=False) as z:
  t=torch.from_numpy(z['t'].copy()).double();x=torch.from_numpy(z['x'].copy()).double()
  nh=int(z['n_h']) if 'n_h' in z else int(z['n_hess'])
 if limit is not None: t=t[:limit];x=x[:limit];nh=min(nh,limit)
 truth=build_case_i(eq.d,dtype=torch.float64)
 pp=[];gg=[];tt=[];rg=[]
 model.eval()
 for k in range(0,len(t),128):
  tc=t[k:k+128].to(device,torch.float32)
  xc=x[k:k+128].to(device,torch.float32).requires_grad_(True)
  with torch.enable_grad():
   y=model(torch.cat([tc,xc],1));g=torch.autograd.grad(y.sum(),xc)[0]
  pp.append(y.detach().cpu().double());gg.append(g.detach().cpu().double())
  with torch.no_grad():
   tt.append(truth.exact_solution(t[k:k+128],x[k:k+128]));rg.append(truth.u_x(t[k:k+128],x[k:k+128]))
 pred=torch.cat(pp);grad=torch.cat(gg);ref=torch.cat(tt);gref=torch.cat(rg)
 results={'value_rRMSE':ratio(pred,ref),'gradient_rRMSE':ratio(grad,gref),
          'rMAE':float((pred-ref).abs().sum()/ref.abs().sum().clamp_min(1e-14)),
          'g_rMAE':float(((grad-gref).abs().sum(0)/gref.abs().sum(0).clamp_min(1e-14)).mean()),
          'n_test':len(t)}
 e_h=r_h=e_f=r_f=res_sq=res_timefd_sq=0.
 for k in range(0,nh,hess_block):
  tx=t[k:k+hess_block].to(device,torch.float32).requires_grad_(True)
  xx=x[k:k+hess_block].to(device,torch.float32).requires_grad_(True)
  with torch.enable_grad():
   y=model(torch.cat([tx,xx],1));dt=torch.autograd.grad(y.sum(),tx,retain_graph=True)[0]
   dx=torch.autograd.grad(y.sum(),xx,create_graph=True,retain_graph=True)[0]
   rows=[torch.autograd.grad(dx[:,j].sum(),xx,retain_graph=(j<eq.d-1))[0].detach() for j in range(eq.d)]
  H=torch.stack(rows,dim=1).cpu().double()
  t64=t[k:k+len(H)];x64=x[k:k+len(H)]
  href=truth.u_hessian(t64,x64)
  e_h+=float(((H-href)**2).sum());r_h+=float((href**2).sum())
  F=.25*H.diagonal(dim1=1,dim2=2).abs().sum(1,keepdim=True)
  Fref=.25*href.diagonal(dim1=1,dim2=2).abs().sum(1,keepdim=True)
  e_f+=float(((F-Fref)**2).sum());r_f+=float((Fref**2).sum())
  resid=dt.detach().cpu().double()+.5*H.diagonal(dim1=1,dim2=2).sum(1,keepdim=True)+F-truth.exact_source_h(t64,x64)
  res_sq+=float((resid**2).sum())
  tfd=time_derivative(model,tx.detach(),xx.detach()).detach().cpu().double()
  rfd=tfd+.5*H.diagonal(dim1=1,dim2=2).sum(1,keepdim=True)+F-truth.exact_source_h(t64,x64)
  res_timefd_sq+=float((rfd**2).sum())
 results.update({'hessian_rRMSE_posthoc_AD':math.sqrt(e_h/max(r_h,1e-30)),
                 'functional_rRMSE_posthoc_AD':math.sqrt(e_f/max(r_f,1e-30)),
                 'continuous_residual_RMSE_posthoc_AD':math.sqrt(res_sq/nh),
                 'continuous_residual_RMSE_timeFD':math.sqrt(res_timefd_sq/nh),
                 'n_hessian_eval':nh,'bank_sha256':sha256(bank_path),
                 'evaluation':'same frozen Case I test states; tensor derivatives by post-hoc AD'})
 return results
