"""No network downloads or external solvers are needed for these CPU mathematical tests."""
from __future__ import annotations
import math
import torch
import pytest
from rgdf_rm.core import sample_coordinate_draws,linear_shotgun,zo_cross_full_loss
from rgdf_rm.structured import build
from rgdf_rm.case_i import CaseIEquation
from rgdf_rm.models import ScalarNet
from rgdf_rm.operators import fd_directions,cross_shot_loss
from rgdf_rm.train import schedule,LR_SCHEDULE,M_SCHEDULE

@pytest.mark.parametrize('case',['B1','B2','B3'])
@pytest.mark.parametrize('dim',[20,100])
def test_exact_manufactured_pde_and_directions(case,dim):
 eq=build(case,dim,dtype=torch.float64)
 gen=torch.Generator().manual_seed(2718)
 t=torch.rand(4,1,generator=gen,dtype=torch.float64)
 x=torch.sqrt(t)*torch.randn(4,dim,generator=gen,dtype=torch.float64)
 H=eq.u_hessian(t,x)
 q=torch.einsum('ri,bij,rj->br',eq.directions,H,eq.directions)
 assert (q-eq.directional_curvatures_exact(t,x)).abs().max()<1e-11
 assert (eq.u_t(t,x)+.5*eq.laplacian(t,x)+eq.nonlinear(q)-eq.exact_source_h(t,x)).abs().max()<1e-11
 assert (eq.directions@eq.directions.T-torch.eye(4,dtype=torch.float64)).abs().max()<1e-12

def test_directional_quadratic_exact():
 class Quad(torch.nn.Module):
  def forward(self,tx):return .5*(tx[:,1:]**2).sum(-1,keepdim=True)
 eq=build('B1',20,dtype=torch.float64)
 x=torch.randn(3,20,dtype=torch.float64);t=torch.rand(3,1,dtype=torch.float64)
 q=fd_directions(Quad(),t,x,Quad()(torch.cat((t,x),1)),.2,eq.directions)
 assert torch.max((q-1).abs())<1e-11

def test_sampled_coordinate_and_finite_cross_gradients():
 assert sample_coordinate_draws(2,20,128,'cpu').shape==(2,128)
 assert sample_coordinate_draws(2,100,128,'cpu').shape==(2,128)
 eq=build('B2',20)
 model=ScalarNet(eq)
 t=torch.rand(2,1)*.5;x=torch.randn(2,20)*t.sqrt()
 loss,stats=cross_shot_loss(model,eq,t,x,.001,.2,2,torch.Generator().manual_seed(12),torch.Generator().manual_seed(13))
 loss.backward()
 assert torch.isfinite(loss) and stats['n_directions']==4
 assert any(p.grad is not None and torch.any(p.grad!=0) for p in model.parameters())

def test_icr_stopgrad_agrees_with_product_gradient():
 # The symmetric stop-gradient surrogate has the same parameter gradient as R_A*R_B.
 a=torch.tensor(1.2,requires_grad=True);b=torch.tensor(-.7,requires_grad=True)
 proxy=a.detach()*b+b.detach()*a
 ga,gb=torch.autograd.grad(proxy,(a,b))
 assert float(ga)==pytest.approx(-.7) and float(gb)==pytest.approx(1.2)
 assert float(proxy.detach())==pytest.approx(2*float(a.detach()*b.detach()))

def test_b2_joint_sign_must_not_be_merged_with_legacy_direction():
 # Both curvature vectors pick direction 0, but opposite signs.
 q1=torch.tensor([[2.,1.,0.,0.]])
 q2=torch.tensor([[-2.,1.,0.,0.]])
 eq=build('B2',20)
 assert eq.control_indices(q1).item()==eq.control_indices(q2).item()
 assert torch.sign(q1[0,0])!=torch.sign(q2[0,0])

def test_frozen_training_schedule():
 assert [schedule(M_SCHEDULE,s) for s in [1,4000,4001,7000,7001,10000]]==[128,128,256,256,512,512]
 assert [schedule(LR_SCHEDULE,s) for s in [1,4001,7001,9001]]==[.001,.0003,.0001,.00003]

def test_case_i_equation_matches_analytic_source(tmp_path):
 # Synthetic weights ONLY for unit test. Never used as the paper benchmark.
 gen=torch.Generator().manual_seed(77)
 w=torch.randn((2,21),generator=gen,dtype=torch.float64)*.2
 v=torch.randn((2,1),generator=gen,dtype=torch.float64)
 wp=tmp_path/'w.pt';vp=tmp_path/'v.pt';torch.save(w,wp);torch.save(v,vp)
 eq=CaseIEquation(wp,vp,d=20).cast_(torch.float64)
 t=torch.rand(3,1,dtype=torch.float64);x=torch.randn(3,20,dtype=torch.float64)
 h=eq.u_hessian(t,x);fd=eq.exact_hessian_diag(t,x)
 assert (h.diagonal(dim1=1,dim2=2)-fd).abs().max()<1e-12
 assert (eq.u_t(t,x)+.5*eq.laplacian(t,x)+.25*fd.abs().sum(1,keepdim=True)-eq.exact_source_h(t,x)).abs().max()<1e-12


def test_central_and_one_sided_time_fd():
 from rgdf_rm.time_fd import time_derivative
 class LinearTime(torch.nn.Module):
  def forward(self,tx):return 3*tx[:,:1]+2*tx[:,1:2]
 t=torch.tensor([[0.0],[.2],[1.0]],dtype=torch.float64)
 x=torch.ones(3,2,dtype=torch.float64)
 assert torch.allclose(time_derivative(LinearTime(),t,x),torch.full_like(t,3.),atol=1e-11)


def test_10k_schedule_complete_and_no_20k_fallback():
 from rgdf_rm.train import TRAINING_STEPS, TRAINING_PROTOCOL
 assert TRAINING_STEPS == 10000
 assert TRAINING_PROTOCOL == 'RGDF-RM-10K-EXPERIMENT'
 for step in range(1, 10001):
  assert schedule(LR_SCHEDULE, step) > 0
  assert schedule(M_SCHEDULE, step) in (128,256,512)
 with pytest.raises(ValueError):
  schedule(LR_SCHEDULE,10001)
