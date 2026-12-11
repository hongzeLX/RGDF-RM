"""RGDF--RM 10K experiment summaries; training times are always printed."""
import argparse,csv,json,statistics
from pathlib import Path

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--runs',default='runs_10k');ap.add_argument('--out',default='runs_10k/rgdf_rm_10k_summary.csv');a=ap.parse_args()
 rows=[]
 for c in ['CaseI','B1','B2','B3']:
  for d in [20,100]:
   rs=[]
   for s in [2101,2102,2103]:
    path=Path(a.runs)/f'{c}_d{d}_seed{s}'/'result.json'
    if path.exists():
     v=json.loads(path.read_text())
     if (v.get('status')=='COMPLETE_10K' and v.get('optimizer_steps')==10000
         and v.get('config',{}).get('training_protocol')=='RGDF-RM-10K-EXPERIMENT'):
      rs.append(v)
   if not rs:continue
   result={'case':c,'dimension':d,'n_seeds':len(rs),'optimizer_steps':10000,'training_protocol':'10K_EXPERIMENT'}
   for metric in ['value_rRMSE','gradient_rRMSE','hessian_rRMSE_posthoc_AD','functional_rRMSE_posthoc_AD','continuous_residual_RMSE_posthoc_AD','continuous_residual_RMSE_timeFD','directional_hessian_rRMSE','action_accuracy_joint_direction_sign','action_accuracy_direction_only_legacy','action_accuracy_joint_pair']:
    vs=[row['metrics'][metric] for row in rs if metric in row['metrics']]
    if not vs:continue
    result[metric+'_mean']=statistics.mean(vs)
    result[metric+'_sample_sd']=statistics.stdev(vs) if len(vs)>1 else None
   result['time_seconds_mean']=statistics.mean(v['elapsed_train_seconds'] for v in rs)
   result['time_seconds_sample_sd']=(statistics.stdev(v['elapsed_train_seconds'] for v in rs) if len(rs)>1 else None)
   rows.append(result)
 Path(a.out).parent.mkdir(parents=True,exist_ok=True)
 headers=sorted({k for row in rows for k in row});
 with open(a.out,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=headers);w.writeheader();w.writerows(rows)
 print(json.dumps({'groups':len(rows),'file':a.out,'all_8_groups_have_three_seeds':len(rows)==8 and all(x['n_seeds']==3 for x in rows),'training_protocol':'10K_EXPERIMENT'}))
 print('\n=== 10,000-step RGDF-RM training times (seconds) ===')
 print(f"{'Case':<7} {'Dim':>5} {'N':>3} {'Mean +/- sample SD (s)':>26} {'ms/step':>11}")
 for r in rows:
  mean=r['time_seconds_mean'];sd=r['time_seconds_sample_sd']
  label=f"{mean:.2f} +/- {sd:.2f}" if sd is not None else f"{mean:.2f} (one seed)"
  print(f"{r['case']:<7} {r['dimension']:>5} {r['n_seeds']:>3} {label:>26} {mean/10:>11.3f}")
 print('These are 10K experimental runtimes, NOT the reported 20K manuscript runtimes.')

if __name__=='__main__':main()
