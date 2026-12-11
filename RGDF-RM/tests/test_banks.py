from pathlib import Path
import torch,numpy as np
from rgdf_rm.data import bank_path,prepare_banks
from rgdf_rm.eval_structured import ensure_bank,metrics_from_predictions
from rgdf_rm.structured import build

def test_original_casei_common_banks_and_b123_generated_bank(tmp_path):
 with np.load(bank_path('CaseI',20),allow_pickle=False) as z:
  assert z['t'].shape==(4096,1) and z['x'].shape==(4096,20) and int(z['n_h'])==256
 bank=tmp_path/'bank.npz';dig=ensure_bank(bank,20,6,2,seed=20261231)
 assert dig==ensure_bank(bank,20,6,2,seed=20261231)
 with np.load(bank,allow_pickle=False) as z:
  t=torch.from_numpy(z['t'].copy());x=torch.from_numpy(z['x'].copy())
 eq=build('B3',20,dtype=torch.float64)
 m=metrics_from_predictions(eq,t,x,eq.exact_solution(t,x),eq.u_x(t,x),eq.u_hessian(t[:2],x[:2]),2)
 assert m['hessian_rRMSE_posthoc_AD']<1e-12
 assert m['action_accuracy_joint_pair']==1.
