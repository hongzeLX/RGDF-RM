"""RGDF--RM 10K-step experimental training, 20D/100D Case I and B1--B3.

The 10K variant retains the original source archives' RNG streams,
ELU hard-terminal network, antithetic randomized generator, centered directional
FD and symmetric stop-gradient ICR surrogate. The LR/probe phases are scaled
to 10,000 optimizer updates; this is a new experiment, NOT the 20K paper run.
Only RGDF--RM is trained.
"""
from __future__ import annotations
import hashlib,json,math,os,random,time
from pathlib import Path
import numpy as np
import torch
from .models import ScalarNet
from .structured import build
from .data import build_case_i,bank_path,prepare_banks,sha256,PROVENANCE
from .operators import cross_shot_loss,case_i_cross_loss
from .eval_structured import evaluate_model as eval_structured
from .eval_case_i import evaluate_model as eval_case_i

TRAINING_STEPS=10000
TRAINING_PROTOCOL="RGDF-RM-10K-EXPERIMENT"
LR_SCHEDULE=((1,4000,.001),(4001,7000,.0003),(7001,9000,.0001),(9001,10000,.00003))
M_SCHEDULE=((1,4000,128),(4001,7000,256),(7001,10000,512))
FINAL_SEEDS=(2101,2102,2103)

def schedule(s,step):
 for lo,hi,value in s:
  if lo<=step<=hi:return value
 raise ValueError('Step is outside the frozen schedule')

def seed_everything(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def json_write(path,record):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(record,indent=2,sort_keys=True,allow_nan=False,default=str)+'\n');tmp.replace(p)

def sha_json(obj):
 return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def source_digest():
 here=Path(__file__).resolve().parent
 files=sorted(here.glob('*.py'))
 h=hashlib.sha256()
 for f in files:h.update(f.name.encode()+f.read_bytes())
 return h.hexdigest()

def snapshot(path,model,opt,ema,generators,config,step,elapsed):
 payload={'step':step,'model':model.state_dict(),'optimizer':opt.state_dict(),
          'ema':ema,'generators':{k:g.get_state() for k,g in generators.items()},
          'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),
          'python_rng':random.getstate(),'config_sha256':sha_json(config),'elapsed':elapsed}
 if torch.cuda.is_available():payload['cuda_rng']=torch.cuda.get_rng_state_all()
 p=Path(path);tmp=p.with_suffix('.tmp');torch.save(payload,tmp);os.replace(tmp,p)

def restore(path,model,opt,generators,config):
 # Only restore a locally generated checkpoint from a trusted run directory.
 state=torch.load(path,map_location='cpu',weights_only=False)
 if state['config_sha256']!=sha_json(config):raise ValueError('Refusing resume with different source, data or configuration')
 model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
 for k,g in generators.items():g.set_state(state['generators'][k].cpu())
 torch.set_rng_state(state['torch_rng']);np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
 if torch.cuda.is_available() and 'cuda_rng' in state:torch.cuda.set_rng_state_all(state['cuda_rng'])
 return state['step'],state['elapsed'],state['ema']

def quick_value(model,eq,seed=99117,n=256,device='cpu'):
 gen=torch.Generator(device='cpu').manual_seed(seed)
 t=torch.rand((n,1),generator=gen,dtype=torch.float64)
 x=torch.sqrt(t)*torch.randn((n,eq.d),generator=gen,dtype=torch.float64)
 truth=(build_case_i(eq.d,dtype=torch.float64) if eq.__class__.__name__=='CaseIEquation' else build(eq.spec.case,eq.d,4,.25,dtype=torch.float64))
 with torch.no_grad():
  target=truth.exact_solution(t,x)
  pred=model(torch.cat([t.to(device,torch.float32),x.to(device,torch.float32)],1)).detach().cpu().double()
 return float(torch.linalg.vector_norm(pred-target)/torch.linalg.vector_norm(target).clamp_min(1e-14))

def run(args):
 case=args.case;dim=args.dim;seed=args.seed
 steps=args.steps if args.steps is not None else (2 if args.pilot else TRAINING_STEPS)
 if not args.pilot:
  if steps!=TRAINING_STEPS or seed not in FINAL_SEEDS or args.m is not None or args.k is not None:
   raise ValueError('10K experiment mode is frozen to 10,000 steps and seeds 2101/2102/2103; overrides require --pilot')
 if steps<1 or (args.eval_every<1) or args.hessian_block<1:raise ValueError('Invalid training control')
 m_override=args.m if args.pilot and args.m is not None else None
 k_override=args.k if args.pilot and args.k is not None else None
 if args.m is not None and args.m<1 or args.k is not None and args.k<1:raise ValueError('Invalid probe budget')
 device=torch.device(args.device)
 if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but PyTorch CUDA unavailable; use --device cpu for smoke')
 if not args.pilot:prepare_banks()
 bank=Path(args.test_bank).resolve() if args.test_bank else bank_path(case,dim).resolve()
 if not bank.is_file():raise FileNotFoundError(f'Test bank missing {bank}; run python -m rgdf_rm.cli prepare')
 if not args.pilot:
  required=bank_path(case,dim).resolve()
  if bank!=required:raise ValueError('Paper mode must use the published frozen common bank')
  if case=='CaseI' and sha256(bank)!=PROVENANCE['caseI_parameter_shas'][str(dim)]['bank_sha256']:
   raise ValueError('Case I original frozen bank SHA mismatch')
  if case!='CaseI':
   from .eval_structured import ensure_bank
   if sha256(bank)!=ensure_bank(bank,dim):raise ValueError('B1-B3 frozen bank changed')
 seed_everything(seed)
 torch.set_default_dtype(torch.float32)
 eq=build_case_i(dim,device=device,dtype=torch.float32) if case=='CaseI' else build(case,dim,4,.25,device=device,dtype=torch.float32)
 model=ScalarNet(eq,hidden=64,activation='elu').to(device=device,dtype=torch.float32)
 opt=torch.optim.Adam(model.parameters(),lr=.001)
 ema={k:v.detach().clone() for k,v in model.state_dict().items()}
 out=Path(args.out or f'runs_10k/{case}_d{dim}_seed{seed}').resolve();out.mkdir(parents=True,exist_ok=True)
 marker=out/('PILOT_COMPLETE' if args.pilot else 'COMPLETE_10K')
 if marker.exists():raise FileExistsError(f'Run already marked finished: {marker}')
 cf={'method':'RGDF-RM','training_protocol':TRAINING_PROTOCOL,'paper_protocol':False,'historical_training_name':'ZO_XFULL' if case=='CaseI' else 'Shotgun-FD S1',
     'case':case,'d':dim,'seed':seed,'model':'3x64 ELU scalar hard-terminal','batch_size':32,
     'dt':.001,'epsilon':.2,'steps':steps,'lr_schedule':LR_SCHEDULE,'m_schedule':M_SCHEDULE,
     'K_total_coordinates_per_branch':128 if case=='CaseI' else None,
     'nonlinear_direction_count':dim if case=='CaseI' else 4,
     'caseI_coordinate_budget_override':k_override,
     'gaussian_probe_budget_override':m_override,
     'operator':('independent full-budget random coordinate FD in each ICR branch' if case=='CaseI' else 'deterministic 4-direction FD shared across two ICR branches'),
     'ema_beta':.995,'reference_diffusion':'identity','no_training_spatial_second_order_AD':True,
     'source_sha256':source_digest(), 'evaluation_bank_sha256':sha256(bank),
     'problem_spec':(eq.spec.canonical() if case!='CaseI' else {'case':'CaseI','dimension':dim,'w_sha256':sha256(eq.w_path) if hasattr(eq,'w_path') else PROVENANCE['caseI_parameter_shas'][str(dim)]['w_sha256'],'v_sha256':PROVENANCE['caseI_parameter_shas'][str(dim)]['v_sha256']}),
     'mode':'PILOT_NONPAPER' if args.pilot else 'TEN_K_EXPERIMENT','eval_every':args.eval_every}
 cfgfile=out/'config.json';check=out/'resume_state.pt'
 gens={name:torch.Generator(device=device).manual_seed(seed+offset) for name,offset in [('base',100003),('probe_a',200003),('probe_b',300007)]}
 start_step=0;prior=0.
 if check.exists():
  start_step,prior,ema=restore(check,model,opt,gens,cf)
  if json.loads(cfgfile.read_text())!=json.loads(json.dumps(cf)):raise ValueError('Existing config differs')
 else:
  if cfgfile.exists() and json.loads(cfgfile.read_text())!=json.loads(json.dumps(cf)):raise ValueError('Cannot overwrite another configuration')
  json_write(cfgfile,cf)
 if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
 start=time.perf_counter()
 for step in range(start_step+1,steps+1):
  m=int(m_override if m_override is not None else schedule(M_SCHEDULE,step));lr=float(schedule(LR_SCHEDULE,step))
  for g in opt.param_groups:g['lr']=lr
  t=torch.rand((32,1),generator=gens['base'],device=device,dtype=torch.float32)*(.999)
  x=torch.sqrt(t)*torch.randn((32,dim),generator=gens['base'],device=device,dtype=torch.float32)
  opt.zero_grad(set_to_none=True);model.train()
  if case=='CaseI':
   K=int(k_override if k_override is not None else 128)
   loss,meta=case_i_cross_loss(model,eq,t,x,.001,m,.2,K,gens['probe_a'],gens['probe_b'])
   info={'cross_product':float(meta['cross_product'].detach()),'m_branch':m,'K_per_branch':K}
  else:
   loss,info=cross_shot_loss(model,eq,t,x,.001,.2,m,gens['probe_a'],gens['probe_b'])
  if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at {step}')
  loss.backward()
  for p in model.parameters():
   if p.grad is not None and not torch.isfinite(p.grad).all():raise FloatingPointError(f'Nonfinite gradient at step {step}')
  opt.step()
  with torch.no_grad():
   for k,p in model.state_dict().items():ema[k].mul_(.995).add_(p,alpha=.005)
  if step%args.eval_every==0 or step==steps:
   elapsed=prior+time.perf_counter()-start
   rec={'step':step,'walltime_train_sec':elapsed,'lr':lr,'loss_pseudovalue':float(loss.detach()),
        'value_rRMSE_diagnostic_raw':quick_value(model,eq,device=device),'operator':info}
   with (out/'history.jsonl').open('a') as f:f.write(json.dumps(rec,allow_nan=False)+'\n')
   snapshot(check,model,opt,ema,gens,cf,step,elapsed)
   print(json.dumps({'event':'PROGRESS','case':case,'dim':dim,'seed':seed,'step':step,'m':m,'time':elapsed}),flush=True)
 elapsed=prior+time.perf_counter()-start
 raw={k:v.detach().clone() for k,v in model.state_dict().items()}
 eval_fn=eval_case_i if case=='CaseI' else eval_structured
 raw_metrics=eval_fn(model,eq,bank,device,hess_block=args.hessian_block)
 model.load_state_dict(ema)
 ema_metrics=eval_fn(model,eq,bank,device,hess_block=args.hessian_block)
 torch.save({'state_dict':raw,'step':steps,'source_sha256':cf['source_sha256'],'config_sha256':sha_json(cf)},out/'final_raw.pt')
 torch.save({'state_dict':ema,'step':steps,'source_sha256':cf['source_sha256'],'config_sha256':sha_json(cf)},out/'final_ema.pt')
 report={'status':'PILOT_NONPAPER' if args.pilot else 'COMPLETE_10K','case':case,'dimension':dim,'seed':seed,
         'optimizer_steps':steps,'elapsed_train_seconds':elapsed,'primary_checkpoint':'final_ema.pt',
         'metrics':ema_metrics,'raw_metrics':raw_metrics,'config':cf,
         'peak_gpu_allocated_MiB':float(torch.cuda.max_memory_allocated(device)/2**20) if device.type=='cuda' else None,
         'peak_gpu_reserved_MiB':float(torch.cuda.max_memory_reserved(device)/2**20) if device.type=='cuda' else None,
         'environment':{'torch':torch.__version__,'numpy':np.__version__,'cuda':torch.version.cuda,'device':str(device)}}
 json_write(out/'result.json',report);marker.write_text('OK\n')
 print(json.dumps({'event':'DONE','case':case,'dim':dim,'seed':seed,'value_rRMSE':ema_metrics['value_rRMSE']}),flush=True)
