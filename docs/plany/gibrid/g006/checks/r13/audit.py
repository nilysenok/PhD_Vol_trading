"""Independent R13: frozen actions first, then labels and exact accounting."""
from pathlib import Path
import hashlib,json,subprocess,sys,traceback
from collections import defaultdict
import pandas as pd
from model import *
from inputs import HERE,check_card,read
from scoring import assess,decisions

def write(path,rows):
 pd.DataFrame(rows).to_csv(path,index=False,float_format='%.17g')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def blocks(year):
 return [(f'{y}Q{q}',pd.Timestamp(y,3*q-2,1),pd.Timestamp(y,3*q-2,1)+pd.offsets.QuarterBegin(startingMonth=1)) for y in range(2015,year) for q in range(1,5)]+[(str(year),pd.Timestamp(year,1,1),pd.Timestamp(year+1,1,1))]
def main():
 assert sys.argv[1:]==['--early-only']
 check_card();test=subprocess.run([sys.executable,'-B','-W','error',str(HERE/'synthetic.py')],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 (HERE/'test_gate0.log').write_text(test.stdout);assert test.returncode==0
 out=HERE/'calc0';out.mkdir(exist_ok=False)
 write(out/'code_SHA.csv',[dict(path=p.name,sha256=sha(p)) for p in sorted(HERE.glob('*.py'))])
 source=[];sets={}
 for end in ('2016-12-31','2018-12-31'):
  raw,meta=read(end,True);source.append(meta);sets[end]=raw
 assert sets['2018-12-31'].loc[lambda q:q.date.le('2016-12-31')].reset_index(drop=True).equals(sets['2016-12-31'])
 write(out/'input_SHA.csv',source)
 frozen=[];codes=[];params=[];support=[];history=[];work={};markall={};labelrows=[]
 for end,raw in sets.items():
  year=int(end[:4]);branch=f'E{year}';axes,recs=build(raw);training=attach(axes,recs)
  for name in NAMES:
   for r in recs[name]:
    if r['date'].month in (1,4,7,10) and r['date'].day<=3:
     assert at(axes,name,r['date'])==r
    history.append(dict(branch=branch,ticker=name,date=r['date'],d=r['d'],old=r['old'],X=r['X'],Xp=r['Xp'],M=r['M'],Mp=r['Mp'],donors='|'.join(r['donors']),n_donors=len(r['donors']),ok=r['ok'],E5_back=r['backs'][0],E22_back=r['backs'][1],E63_back=r['backs'][2]))
  for block,cut,stop in blocks(year):
   print('POLICY',branch,block,flush=True);rows=[]
   for name in NAMES:
    bundle,tr=fit(training[name],cut);base=dict(branch=branch,block=block,h=22,ticker=name)
    support.append(dict(base,n=len(tr),N=bundle['N'],k=bundle['k'],quarters=len(bundle['deleted']),first=min((r['tp'] for r in tr),default=None),last=max((r['tp'] for r in tr),default=None)))
    for exclusion,m in [('all',bundle['full']),*bundle['deleted'].items()]:
     for key,(n,s) in m['sums'].items():
      var=key[0];mu=marginal(m,key[1],var) if var in ('X','Xp') else conditional(m,key[1],key[2],var)
      params.append(dict(base,excluded=exclusion,rule=var,x=key[1],z=key[2] if len(key)==3 else None,n=n,S=str(s),mu_exact=str(mu),mu=float(mu)))
     params.append(dict(base,excluded=exclusion,rule='U',x=None,z=None,n=m['n'],S=str(m['total']),mu_exact=str(m['mu']),mu=float(m['mu']) if m['mu'] is not None else None))
    for r in recs[name]:
     if not cut<=r['date']<stop:continue
     p=predict(bundle,r);row=dict(r,**p,branch=branch,block=block,h=22);rows.append(row)
     frozen.append(dict(base,date=r['date'],**{s:float(p['levels'][s]) for s in RULES}))
     codes.append(dict(base,date=r['date'],**{f'E{w}':w for w in WIDTHS},**p['codes'],N=p['N'],k=p['k'],H=str(p['H']),supported=p['supported'],candidate=p['candidate'],stable=p['stable'],kept=p['codes']['C']!=p['codes']['A'] and p['levels']['C']!=p['levels']['A'],mask=p['mask'],control=p['eligible']))
   work[branch,block]=(axes,cut,stop,rows)
 write(out/'forecasts.csv',frozen);write(out/'codes.csv',codes);write(out/'params.csv',params);write(out/'support.csv',support);write(out/'history.csv',history)
 write(out/'frozen.csv',[dict(path=n,sha256=sha(out/n)) for n in ('forecasts.csv','codes.csv','params.csv','support.csv','history.csv','input_SHA.csv')])
 print('ACTION_FREEZE_COMPLETE',flush=True)
 ledger=[];dates=[]
 for (branch,block),(axes,cut,stop,rows) in work.items():
  print('SCORE',branch,block,flush=True)
  for r in rows:
   dd,yy=axes[r['ticker']];k=dd.index(r['date']);tp=dd[k+22] if k+22<len(dd) else None
   status='unavailable' if tp is None else ('outside' if not cut<=tp<stop else ('zero' if yy[k+22]==0 else 'ok'))
   y=yy[k+22] if status in ('ok','zero') else None
   r.update(tp=tp if status in ('ok','zero') else None,Y=y,status=status)
   labelrows.append(dict(branch=branch,block=block,h=22,ticker=r['ticker'],date=r['date'],tp=r['tp'],rv=float(y) if y is not None else None,status=status))
  ll,dt,marks=assess(rows,block in ('2016','2018'));markall.setdefault(branch,{})[block]=marks
  for l in ll:ledger.append(dict(branch=branch,block=block,h=22,full_openings=0,test2019_openings=0,**l))
  for d in dt:dates.append(dict(branch=branch,block=block,h=22,**d))
 write(out/'labels.csv',labelrows);write(out/'R13_EARLY_LEDGER.csv',ledger);write(out/'dates.csv',dates);write(out/'decision.csv',decisions(markall))
 assert len(ledger)==544 and sum(l['attempts'] for l in ledger)==180
 for frame in ('forecasts.csv','codes.csv','labels.csv'):
  q=pd.read_csv(out/frame,dtype=str,keep_default_na=False)
  a=q[(q.branch=='E2016')&q.block.str.startswith('2015')].drop(columns='branch').reset_index(drop=True)
  b=q[(q.branch=='E2018')&q.block.str.startswith('2015')].drop(columns='branch').reset_index(drop=True)
  assert a.equals(b),frame
 write(out/'manifest.csv',[dict(path=p.name,sha256=sha(p)) for p in sorted(out.glob('*.csv')) if p.name!='manifest.csv'])
 print('OWN_LEDGER_AND_DECISION_FROZEN',len(ledger),flush=True)
if __name__=='__main__':
 try:main()
 except BaseException:
  (HERE/'FAIL0.txt').write_text(traceback.format_exc());raise
