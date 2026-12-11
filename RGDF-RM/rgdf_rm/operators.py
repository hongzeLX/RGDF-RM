"""The archived E-series Cross-Shot construction, with full deterministic
FD evaluated only in the r directions demanded by the PDE.

Two independent Gaussian shotguns, common deterministic nonlinearity:
R_A = L_A+F(q_FD)-h, R_B=L_B+F(q_FD)-h.
Loss = mean(stopgrad(R_A)*R_B + stopgrad(R_B)*R_A).
There is no AD in the training operator.
"""
import torch
from .core import linear_shotgun


def fd_directions(model,t,x,u0,eps,vectors,block=8):
    B,d=x.shape
    r=vectors.size(0)
    ans=[]
    for k in range(0,r,block):
        dirs=vectors[k:k+block]
        q=len(dirs)
        xp=(x[:,None,:]+eps*dirs[None,:,:]).reshape(B*q,d)
        xm=(x[:,None,:]-eps*dirs[None,:,:]).reshape(B*q,d)
        ts=t[:,None,:].expand(B,q,1).reshape(B*q,1)
        plus=model(torch.cat([ts,xp],1)).reshape(B,q,1)
        minus=model(torch.cat([ts,xm],1)).reshape(B,q,1)
        ans.append(((plus+minus-2*u0[:,None,:])/eps**2).squeeze(-1))
    return torch.cat(ans,1)


def cross_shot_loss(model,eq,t,x,dt,eps,m,g_a,g_b):
    u0=model(torch.cat([t,x],1))
    q=fd_directions(model,t,x,u0,eps,eq.directions)
    nl=eq.ffi(t,x,u0,q)
    la=linear_shotgun(model,t,x,u0,dt,m,1.,g_a)
    lb=linear_shotgun(model,t,x,u0,dt,m,1.,g_b)
    ra=la+nl;rb=lb+nl
    loss=(ra.detach()*rb+rb.detach()*ra).mean()
    return loss,{'cross_product':float((ra.detach()*rb.detach()).mean()),
                 'squared_branch_mean':float((ra.detach().square()+rb.detach().square()).mean()*.5),
                 'm_branch':m,'n_directions':eq.r,'n_fd_values_per_state':2*eq.r}


# Case I retains the original V9 two-branch, K=128 sampled-coordinate construction.
from .core import zo_cross_full_loss as case_i_cross_loss
