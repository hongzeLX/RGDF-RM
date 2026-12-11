"""Reviewer-facing command line for RGDF--RM only."""
from __future__ import annotations
import argparse,json
from .data import download_features,prepare_banks

def main():
 p=argparse.ArgumentParser(description='RGDF--RM (JCP) 10K-step experimental variant; not the 20K manuscript protocol')
 sub=p.add_subparsers(dest='command',required=True)
 prep=sub.add_parser('prepare',help='verify evaluation banks and official fixed Case I PDE parameter tensors')
 prep.add_argument('--offline',action='store_true')
 s=sub.add_parser('train',help='run 10,000-step RGDF--RM experiment (not the published 20,000-step protocol)')
 s.add_argument('--case',required=True,choices=['CaseI','B1','B2','B3'])
 s.add_argument('--dim',type=int,required=True,choices=[20,100])
 s.add_argument('--seed',type=int,required=True)
 s.add_argument('--device',default='cuda:0')
 s.add_argument('--out',default=None)
 s.add_argument('--test-bank',default=None)
 s.add_argument('--pilot',action='store_true',help='a short non-paper diagnostic; results must not be cited')
 s.add_argument('--steps',type=int,default=None)
 s.add_argument('--m',type=int,default=None,help='probe count override only in pilot mode')
 s.add_argument('--k',type=int,default=None,help='coordinate budget override only in pilot mode for Case I')
 s.add_argument('--eval-every',type=int,default=1000)
 s.add_argument('--hessian-block',type=int,default=2)
 a=p.parse_args()
 if a.command=='prepare':
  for d in (20,100):download_features(d,offline=a.offline)
  print(json.dumps(prepare_banks(),indent=2))
 elif a.command=='train':
  from .train import run
  run(a)

if __name__=='__main__':main()
