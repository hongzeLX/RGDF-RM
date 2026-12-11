"""Frozen common evaluation bank and ratio-of-summed-squares metrics.

The bank (t,x) is method independent and may be passed to DPI/ZOD/D2SRM.
Never use true solution values for training or checkpoint selection.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from .time_fd import time_derivative
from .structured import build

def sha_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def ensure_bank(path,d,n=4096,n_hess=256,seed=20261231):
    path=Path(path)
    if n<1 or n_hess<1 or n_hess>n:raise ValueError('Invalid bank sizes')
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        gen=torch.Generator(device='cpu').manual_seed(seed)
        # Freeze independent (t, X_t) with t~Uniform[0,T] and X_t=sqrt(t)Z.
        t=torch.rand((n,1),dtype=torch.float64,generator=gen)
        x=torch.sqrt(t)*torch.randn((n,d),dtype=torch.float64,generator=gen)
        tmp=path.with_suffix('.temp.npz')
        np.savez_compressed(tmp,t=t.numpy(),x=x.numpy(),
                            d=np.array(d),n=np.array(n),n_hess=np.array(n_hess),seed=np.array(seed))
        try:tmp.replace(path)
        except OSError:
            if not path.exists():raise
            tmp.unlink(missing_ok=True)
    with np.load(path,allow_pickle=False) as z:
        if (z['t'].shape!=(n,1) or z['x'].shape!=(n,d) or
            int(z['d'])!=d or int(z['n'])!=n or int(z['n_hess'])!=n_hess or int(z['seed'])!=seed):
            raise ValueError('Frozen evaluation bank metadata mismatch; refusing comparison')
    return sha_file(path)


def _ratio(err,ref):
    return float(torch.linalg.vector_norm(err.double())/
                 torch.linalg.vector_norm(ref.double()).clamp_min(1e-14))


def metrics_from_predictions(eq,t,x,pred_u,pred_grad,pred_hess=None,hess_n=256):
    n=len(t)
    if pred_u.shape!=(n,1) or pred_grad.shape!=(n,eq.d):raise ValueError('Prediction dimensions not matching bank')
    with torch.no_grad():
        val=torch.cat([eq.exact_solution(t[i:i+512],x[i:i+512]) for i in range(0,n,512)])
        grad=torch.cat([eq.u_x(t[i:i+512],x[i:i+512]) for i in range(0,n,512)])
    pred_u=pred_u.double().cpu();pred_grad=pred_grad.double().cpu()
    out={'value_rRMSE':_ratio(pred_u-val,val),
         'gradient_rRMSE':_ratio(pred_grad-grad,grad),
         'rMAE':float((pred_u-val).abs().sum()/val.abs().sum().clamp_min(1e-14)),
         'g_rMAE':float(((pred_grad-grad).abs().sum(0)/grad.abs().sum(0).clamp_min(1e-14)).mean()),
         'n_test':n}
    if pred_hess is not None:
        if pred_hess.shape!=(hess_n,eq.d,eq.d):raise ValueError('Full Hessian shape mismatch')
        h=pred_hess.double().cpu()
        href=eq.u_hessian(t[:hess_n],x[:hess_n]).cpu().double()
        out['hessian_rRMSE_posthoc_AD']=_ratio(h-href,href)
        qpred=torch.einsum('ri,bij,rj->br',eq.directions.cpu().double(),h,eq.directions.cpu().double())
        qref=eq.directional_curvatures_exact(t[:hess_n],x[:hess_n]).cpu().double()
        out['directional_hessian_rRMSE']=_ratio(qpred-qref,qref)
        fpred=eq.nonlinear(qpred)
        fref=eq.nonlinear(qref)
        out['functional_rRMSE_posthoc_AD']=_ratio(fpred-fref,fref)
        out['n_hessian_eval']=hess_n
        if eq.spec.case in ('B2','B3'):
            ap=eq.control_indices(qpred);at=eq.control_indices(qref)
            out['action_accuracy_all']=float((ap==at).all(-1).double().mean()) if ap.ndim==2 else float((ap==at).double().mean())
            if eq.spec.case=='B2':
                out['action_accuracy_direction_only_legacy']=out['action_accuracy_all']
                out['action_accuracy_joint_direction_sign']=float(((ap==at) & (torch.gather(qpred,1,ap[:,None])>=0).squeeze(1).eq((torch.gather(qref,1,at[:,None])>=0).squeeze(1))).double().mean())
                out['action_metric_note']='Original source action_accuracy_all only checks direction; joint direction+sign is new and must not be substituted for historical paper results without re-evaluation.'
            elif eq.spec.case=='B3':
                out['action_accuracy_joint_pair']=out['action_accuracy_all']
    return out


def evaluate_model(model,eq,bank_path,device,hess_block=2):
    with np.load(bank_path,allow_pickle=False) as z:
        t=torch.from_numpy(z['t'].copy()).double()
        x=torch.from_numpy(z['x'].copy()).double()
        n_hess=int(z['n_hess'])
    preds=[];grads=[]
    model.eval()
    for k in range(0,len(t),128):
        td=t[k:k+128].to(device,torch.float32)
        xd=x[k:k+128].to(device,torch.float32).detach().requires_grad_(True)
        with torch.enable_grad():
            y=model(torch.cat([td,xd],1))
            gy=torch.autograd.grad(y.sum(),xd)[0]
        preds.append(y.detach().cpu().double())
        grads.append(gy.detach().cpu().double())
    hh=[];res_sum=0.;res_timefd_sum=0.
    eq64=build(eq.spec.case,eq.d,eq.r,eq.gamma,dtype=torch.float64)
    for k in range(0,n_hess,hess_block):
        td=t[k:k+hess_block].to(device,torch.float32).detach().requires_grad_(True)
        xd=x[k:k+hess_block].to(device,torch.float32).detach().requires_grad_(True)
        with torch.enable_grad():
            y=model(torch.cat([td,xd],1))
            gt=torch.autograd.grad(y.sum(),td,retain_graph=True)[0]
            gx=torch.autograd.grad(y.sum(),xd,create_graph=True,retain_graph=True)[0]
            rows=[]
            for row in range(eq.d):
                rows.append(torch.autograd.grad(gx[:,row].sum(),xd,retain_graph=(row<eq.d-1))[0].detach())
            H=torch.stack(rows,1).double().cpu()
        hh.append(H)
        t64=t[k:k+len(H)];x64=x[k:k+len(H)]
        q=torch.einsum('ri,bij,rj->br',eq.directions.cpu().double(),H,eq.directions.cpu().double())
        residual=gt.detach().cpu().double()+.5*H.diagonal(dim1=1,dim2=2).sum(1,keepdim=True)+eq64.nonlinear(q)-eq64.exact_source_h(t64,x64)
        res_sum+=float(residual.square().sum())
        tf=time_derivative(model,td.detach(),xd.detach()).cpu().double()
        residual_timefd=tf+.5*H.diagonal(dim1=1,dim2=2).sum(1,keepdim=True)+eq64.nonlinear(q)-eq64.exact_source_h(t64,x64)
        res_timefd_sum+=float(residual_timefd.square().sum())
    h=torch.cat(hh)
    eq64=build(eq.spec.case,eq.d,eq.r,eq.gamma,dtype=torch.float64)
    result=metrics_from_predictions(eq64,t,x,torch.cat(preds),torch.cat(grads),h,n_hess)
    result['continuous_residual_RMSE_posthoc_AD']=math.sqrt(res_sum/n_hess)
    result['continuous_residual_RMSE_timeFD']=math.sqrt(res_timefd_sum/n_hess)
    result.update({'bank_sha256':sha_file(bank_path),'eval_protocol':'frozen_uniform_time_brownian_marginals_v1',
                   'hessian_protocol':'first_n_hess_fixed_states','hessian_dtype':'posthoc_float32_model_AD_to_float64_accumulation'})
    for k,v in result.items():
        if isinstance(v,float) and not math.isfinite(v):raise FloatingPointError(f'{k}: nonfinite')
    return result


def evaluate_external_npz(case,d,r,bank,prediction,output):
    eq=build(case,d,r,dtype=torch.float64)
    with np.load(bank,allow_pickle=False) as z:
        t=torch.from_numpy(z['t'].copy()).double();x=torch.from_numpy(z['x'].copy()).double();nh=int(z['n_hess'])
    with np.load(prediction,allow_pickle=False) as z:
        if not all(y in z for y in ('u','grad')):raise ValueError('prediction NPZ requires u,grad and optionally hessian')
        up=torch.from_numpy(z['u'].copy());gp=torch.from_numpy(z['grad'].copy())
        hp=torch.from_numpy(z['hessian'].copy()) if 'hessian' in z else None
    out=metrics_from_predictions(eq,t,x,up,gp,hp,nh)
    out.update({'bank_sha256':sha_file(bank),'prediction_sha256':sha_file(prediction),
                'pde_sha256':eq.parameter_sha256,'method':'EXTERNAL','hessian_metric_available':hp is not None})
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    Path(output).write_text(json.dumps(out,indent=2,allow_nan=False))
    print(json.dumps(out,indent=2))
