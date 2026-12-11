"""Compare the NEW 10K experiment against the OLD 20K manuscript reference.
This comparison is diagnostic; it does NOT establish a 10K reproduction of paper numbers.
"""
import argparse,json,csv,math
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--runs',default='runs_10k');p.add_argument('--reference',default='reference_results/rgdf_rm_24_paper_reference_rows.csv')
 p.add_argument('--relative-tolerance',type=float,default=.5,help='diagnostic only; not a statistical acceptance criterion')
 a=p.parse_args();rows=list(csv.DictReader(open(a.reference)))
 out=[]
 mapping={'value':'value_rRMSE','gradient':'gradient_rRMSE','hessian':'hessian_rRMSE_posthoc_AD','functional':'functional_rRMSE_posthoc_AD'}
 for ref in rows:
  c=ref['case'];d=int(ref['dim']);seed=int(ref['seed']);p=Path(a.runs)/f'{c}_d{d}_seed{seed}'/'result.json'
  if not p.exists():out.append({'case':c,'dim':d,'seed':seed,'status':'MISSING'});continue
  item=json.loads(p.read_text())
  if item.get('status')!='COMPLETE_10K' or item.get('optimizer_steps')!=10000:
   out.append({'case':c,'dim':d,'seed':seed,'status':'NOT_VALID_10K'});continue
  deltas={}
  for k,v in mapping.items():
   current=100*item['metrics'][v]
   expected=float(ref[k])
   deltas[k]={'observed_pct':current,'paper_20k_pct':expected,'relative_difference':abs(current-expected)/max(abs(expected),1.e-12)}
  out.append({'case':c,'dim':d,'seed':seed,'status':'COMPLETE_10K','metrics_vs_20k_paper':deltas})
 print(json.dumps({'complete_10k_experiments':sum(x['status']=='COMPLETE_10K' for x in out),'total':len(out),'reference_is':'historical 20K manuscript','runs':out},indent=2))
 print('WARNING: The 10K schedule differs from the 20K manuscript. This is a diagnostic comparison, NOT a claim of reproduction or acceptance threshold.')

if __name__=='__main__':main()
