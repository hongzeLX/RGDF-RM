"""Integrity-checked benchmark data; no external solver is imported or executed."""
from __future__ import annotations
import hashlib, json, urllib.request
from pathlib import Path
import numpy as np
import torch
from .case_i import CaseIEquation
from .eval_structured import ensure_bank

ROOT = Path(__file__).resolve().parents[1]
PROVENANCE=json.loads((ROOT/'docs/ORIGIN_AND_AUDIT.json').read_text())
DATA=ROOT/'data'
SOURCES={
20:('du-ouyang','ZO4PDE','441558ddb9da82731a54fdd3572c0875d6e58f0d','scripts/fully_nonlinear/case1'),
100:('DeepOptimalControl','DeepPicardIteration','e8616c2f531c9f95299b246a13c1180b8f02822a','scripts/fully_nonlinear/case_1'),
}

def sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1<<20), b''):h.update(block)
 return h.hexdigest()

def feature_paths(d):
 if int(d) not in SOURCES:raise ValueError('Case I frozen only for d=20,100')
 return (DATA/'features'/f'caseI_{d}d_w.pt', DATA/'features'/f'caseI_{d}d_v.pt')

def check_features(d):
 paths=feature_paths(d);expect=PROVENANCE['caseI_parameter_shas'][str(d)]
 for path,key in zip(paths,('w_sha256','v_sha256')):
  if not path.exists():raise FileNotFoundError(f'Missing official Case I data: {path}; run python -m rgdf_rm.cli prepare')
  got=sha256(path)
  if got!=expect[key]:raise ValueError(f'Case I {d}D {path.name} SHA256 mismatch: {got} != {expect[key]}')
 return paths

def download_features(d,offline=False):
 owner,repo,commit,rel=SOURCES[d]
 for path,var in zip(feature_paths(d),('w','v')):
  if path.exists():continue
  if offline:raise FileNotFoundError(f'{path} is missing; supply official tensor or use online prepare')
  url=f'https://raw.githubusercontent.com/{owner}/{repo}/{commit}/{rel}/gbm_2nodes_{var}_{d}d.pt'
  path.parent.mkdir(parents=True,exist_ok=True)
  tmp=path.with_suffix('.download')
  try:
   with urllib.request.urlopen(url, timeout=60) as response, open(tmp,'wb') as f:
    while True:
     block=response.read(1<<20)
     if not block:break
     f.write(block)
   expect=PROVENANCE['caseI_parameter_shas'][str(d)][f'{var}_sha256']
   got=sha256(tmp)
   if got!=expect:raise ValueError(f'Official data hash mismatch {var} {d}D, got {got}; source may have changed')
   tmp.replace(path)
  finally:tmp.unlink(missing_ok=True)
 return check_features(d)

def build_case_i(d,device='cpu',dtype=torch.float32):
 w,v=check_features(d)
 return CaseIEquation(w,v,d=d).to(device=device).cast_(dtype)

def bank_path(case,d):
 return DATA/'banks'/(f'caseI_{d}d.npz' if case=='CaseI' else f'B_d{d}_n4096_h256.npz')

def prepare_banks():
 out={}
 for d in (20,100):
  p=bank_path('CaseI',d);expected=PROVENANCE['caseI_parameter_shas'][str(d)]['bank_sha256']
  if sha256(p)!=expected:raise ValueError(f'Corrupt frozen Case I bank at {p}')
  with np.load(p,allow_pickle=False) as z:
   assert z['t'].shape==(4096,1) and z['x'].shape==(4096,d) and int(z['n_h'])==256
  out[f'CaseI-{d}D']={'sha256':expected,'path':str(p)}
  p=bank_path('B1',d);digest=ensure_bank(p,d,4096,256,20261231)
  # The shipped shared-bank bytes are frozen, independent of future RNG versions.
  frozen=json.loads((ROOT/'docs/EVALUATION_BANK_MANIFEST.json').read_text())
  required=frozen[f'B1-B3-{d}D']['sha256']
  if digest!=required:raise ValueError(f'B1-B3 fixed bank SHA256 mismatch: {digest} != {required}')
  out[f'B1-B3-{d}D']={'sha256':digest,'path':str(p)}
 return out
