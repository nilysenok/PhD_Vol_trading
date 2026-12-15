"""Registered supplementary fields only, no fitting or new evaluation slice."""
import numpy as np,pandas as pd
from compare import HERE,OWN,AUTHOR,read,keyed,compare,own_part

def main():
 results=[];key=['branch','ticker','date']
 a=read(OWN/'features_supplement.csv.gz');b=read(AUTHOR/'features.csv.gz')
 results += [dict(table='features_actions',**r) for r in compare(a,b,key,['u','ok','E5','E22','E63'],True)]
 states=['g','z1','z2','z3','t1','t2','t3','drop_sign'];ws=[f'W{k}' for k in range(22)]
 assert b.loc[b.ok.eq(0),states+ws].isna().all().all()
 results += [dict(table='features_states',**r) for r in compare(a.loc[a.ok.eq(1)],b.loc[b.ok.eq(1)],key,states,True)]
 results += [dict(table='features_W',**r) for r in compare(a.loc[a.ok.eq(1)],b.loc[b.ok.eq(1)],key,ws)]
 print('PASS all30512 feature keys/actions and28244 supported W/state',flush=True)
 key=['branch','block','h','ticker','date']
 for ownfile,authorfile,cols in [('variation_supplement','codes',[f'v{t}{k}' for t in ('z','t') for k in (1,2,3)]),('weights_supplement','weights',['num','den'])]:
  results += [dict(table=ownfile,**r) for r in compare(read(OWN/f'{ownfile}.csv.gz'),read(AUTHOR/f'{authorfile}.csv.gz'),key,cols,True)]
 print('PASS all variation flags and exact weights',flush=True)
 a=own_part('labels').rename(columns={'rv':'y'});a.status=a.status.replace({'beyond_prefix':'prefix'});b=read(AUTHOR/'labels.csv.gz')
 results += [dict(table='labels',**r) for r in compare(a,b,key,['tp','y','status'],True)]
 results += [dict(table='directions',**r) for r in compare(read(OWN/'directions_supplement.csv.gz'),read(AUTHOR/'directions.csv.gz'),['branch','block','h','k'],['n','hit','fraction'])]
 a=own_part('dates');b=read(AUTHOR/'dates.csv.gz')
 # Local date tables carry branch/block/h through the file name.
 frames=[]
 for path in sorted(OWN.glob('E*_dates.csv.gz')):
  x=read(path);branch,block=path.name.split('_')[:2];x['branch']=branch;x['block']=block;x['h']=22;frames.append(x)
 a=pd.concat(frames,ignore_index=True)
 results += [dict(table='dates',**r) for r in compare(a,b,['branch','block','h','rule','tp'],['gain'])]
 print('PASS labels/directions/all date contributions',flush=True)
 ledger=read(OWN/'R14_EARLY_LEDGER.csv.gz');dec=read(AUTHOR/'decision.csv.gz');verdict=read(AUTHOR/'verdict.csv.gz');ownver=read(OWN/'decision.csv.gz')
 cc=own_part('codes');ll=own_part('labels');joint=cc.merge(ll,on=key,validate='one_to_one');joint=joint.loc[joint.active.eq(1)&joint.status.eq('ok')]
 for r in dec.itertuples(index=False):
  k='ABC'.index(r.mechanism)+1;rules=[f'P{k}/W',f'P{k}/T{k}',f'H/H{k}'];v=ledger.loc[ledger.branch.eq(r.branch)&ledger.block.eq(r.block)&ledger.rule.isin(rules)&ledger.kind.eq('contrast')].set_index('rule')
  assert [getattr(r,f'c{i+1}') for i in range(3)]==v.loc[rules,'status'].tolist()
  states=v.status.tolist();status='unavailable' if 'unavailable' in states else 'insufficient_support' if 'insufficient_support' in states else 'fail' if 'fail' in states else 'pass';assert r.status==status
  if k==2:
   x=joint.loc[joint.branch.eq(r.branch)&joint.block.eq(r.block)]
   assert bool(r.represented_z2)==(set(x.z2)=={0,1}) and bool(r.represented_t2)==(set(x.t2)=={0,1})
 for r in verdict.itertuples(index=False):
  k='ABC'.index(r.mechanism)+1
  if r.branch=='ALL':assert r.status==('pass' if ownver.loc[ownver.k.eq(k),'accept'].all() else 'fail')
  else:
   v=ownver.loc[ownver.branch.eq(r.branch)&ownver.k.eq(k)].iloc[0];assert r.status==v.status and r.available==v.available and r.wins==v.passed
   assert r.outer=='fail'
 print('PASS54 block decisions and9 branch/combined verdicts',flush=True)
 pd.DataFrame(results).to_csv(HERE/'COMPARISON_SUPPLEMENT.csv.gz',index=False,compression='gzip')
 print('PASS supplementary comparison')
if __name__=='__main__':main()
