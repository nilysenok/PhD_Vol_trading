"""Registered supplemental counters, hypotheses, labels and all reasons."""
from compare import *
def main():
 assert (OWN/'manifest.csv.gz').is_file()
 a=read(OWN/'ledger_extra.csv.gz');b=read(AUTHOR/'R15A_EARLY_LEDGER.csv.gz');b=b[b.kind.isin(['name','contrast'])];key=['branch','block','h','kind','rule','ticker']
 direction=[t+s for t in ('up','down') for s in ('','_losses','_ties','_harm','_gain')];assert b.loc[b.kind.eq('name'),direction].isna().all().all()
 common=[c for c in a if c not in key and c not in direction];out=compare(a,b,key,common);out+=compare(a[a.kind=='contrast'],b[b.kind=='contrast'],key,direction)
 maxcert=read(OWN/'date_max_cert.csv.gz');own=read(OWN/'R15A_EARLY_LEDGER.csv.gz');compare(maxcert,b[b.kind=='contrast'],['branch','block','h','rule'],['largest_tp'],True);compare(maxcert,own[own.kind=='contrast'].rename(columns={'without_date':'largest_tp'}),['branch','block','h','rule'],['largest_tp'],True)
 labels=own_part('labels');compare(labels,read(AUTHOR/'labels.csv.gz'),['branch','block','h','ticker','date'],['tp','y','status'],True)
 frames=[]
 for path in sorted(OWN.glob('E*_dates.csv.gz')):
  x=read(path);branch,block=path.name.split('_')[:2];x['branch']=branch;x['block']=block;x['h']=22;frames.append(x)
 compare(pd.concat(frames,ignore_index=True),read(AUTHOR/'dates.csv.gz'),['branch','block','h','rule','tp'],['gain'])
 ownverdict=read(OWN/'verdict.csv.gz');authorverdict=read(AUTHOR/'verdict.csv.gz');dec=read(AUTHOR/'decision.csv.gz');ledger=own.set_index(['branch','block','h','kind','rule','ticker'])
 for r in dec.itertuples(index=False):
  required=REQUIRE[r.mechanism];assert r.required.split()==required;states=[ledger.loc[(r.branch,r.block,22,'contrast',rule,'ALL'),'status'] for rule in required]
  assert [getattr(r,f'c{i+1}') for i in range(len(required))]==states
  for i in range(len(required)+1,5):assert pd.isna(getattr(r,f'c{i}'))
  status='unavailable' if 'unavailable' in states else 'insufficient_support' if 'insufficient_support' in states else 'fail' if 'fail' in states else 'pass';assert r.status==status
 for r in authorverdict.itertuples(index=False):
  if r.branch=='ALL':assert r.status==('pass' if ownverdict.loc[ownverdict.mechanism.eq(r.mechanism),'accept'].all() else 'fail')
  else:
   v=ownverdict[ownverdict.branch.eq(r.branch)&ownverdict.mechanism.eq(r.mechanism)].iloc[0];assert (r.status,r.available,r.wins)==(v.status,v.available,v.wins)
   states=[ledger.loc[(r.branch,r.branch[1:],22,'contrast',rule,'ALL'),'status'] for rule in REQUIRE[r.mechanism]];assert r.outer==('unavailable' if 'unavailable' in states else 'insufficient_support' if 'insufficient_support' in states else 'fail' if 'fail' in states else 'pass')
 for r in b[b.kind=='contrast'].itertuples(index=False):
  q=ledger.loc[(r.branch,r.block,22,'contrast',r.rule,'ALL')];reasons=[]
  if q.eligible_rows==0:reasons.append('eligible')
  if r.block in ('2016','2018') and q.eligible_names<9:reasons.append('support')
  for field in ('m17','J','mse_mu','eligible_gain'):
   if not q[field]>0:reasons.append(field)
  if r.block in ('2016','2018'):
   if not q['within']>0:reasons.append('within')
   if q.wins<9:reasons.append('wins')
  reported=set(str(r.reasons).split('|')) if not pd.isna(r.reasons) else set();assert reported==set(reasons),(r.rule,r.branch,r.block,reported,reasons)
 pd.DataFrame(out).to_csv(HERE/'COMPARISON_SUPPLEMENT.csv.gz',index=False,compression='gzip')
 print('PASS624additional contrast/name fields,216exact max dates, all labels/contributions/54decisions/9verdicts/216reason sets')
if __name__=='__main__':main()
