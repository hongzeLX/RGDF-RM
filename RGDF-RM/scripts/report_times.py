#!/usr/bin/env python3
"""Show time/step evidence for all 24 RGDF-RM 10K experiments."""
import argparse, json, statistics
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--runs',default='runs_10k')
    args=ap.parse_args()
    root=Path(args.runs)
    print(f"{'Case':<7} {'D':>4} {'Seed':>6} {'Steps':>7} {'Time(s)':>11} {'ms/step':>10} {'Status':>16}")
    print('-'*72)
    for case in ('CaseI','B1','B2','B3'):
        for dim in (20,100):
            values=[]
            for seed in (2101,2102,2103):
                path=root/f'{case}_d{dim}_seed{seed}'/'result.json'
                if not path.exists():
                    print(f'{case:<7} {dim:>4} {seed:>6} {"-":>7} {"-":>11} {"-":>10} {"MISSING":>16}')
                    continue
                r=json.loads(path.read_text())
                steps=r.get('optimizer_steps',0);elapsed=r.get('elapsed_train_seconds',0.0)
                valid=(steps==10000 and r.get('status')=='COMPLETE_10K'
                    and r.get('config',{}).get('training_protocol')=='RGDF-RM-10K-EXPERIMENT')
                status='COMPLETE_10K' if valid else 'NOT_10K'
                print(f'{case:<7} {dim:>4} {seed:>6} {steps:>7} {elapsed:>11.2f} {elapsed/max(steps,1)*1000:>10.3f} {status:>16}')
                if valid:values.append(elapsed)
            if len(values)==3:
                mu=statistics.mean(values);sd=statistics.stdev(values)
                print(f'  3-seed mean +/- sample SD = {mu:.2f} +/- {sd:.2f} s; mean ms/step = {1000*mu/10000:.3f}\n')
    print('Training time excludes final post-hoc evaluation. No 20K paper result is overwritten.')

if __name__=='__main__':main()
