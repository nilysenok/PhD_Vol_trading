"""Independent R14 early-only auditor; authored before observing reserve outputs."""
from pathlib import Path
from fractions import Fraction as Q
from collections import defaultdict
import hashlib,sys,subprocess,json,gzip,traceback
import numpy as np,pandas as pd
from kernel import *
from scoring import assess,decisions
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5]
SOURCE=ROOT.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
EXPECT={2016:(10955,'48325848f8399749a098964691f3421272fc8c29a538f0cc36ec734f0b33349b'),2018:(19557,'71bbd0acf16fd2126d45a5dc49c3e55e82143ac5e2a34c8a935e045fbf8e1ebc')}
def write(path,rows):pd.DataFrame(rows).to_csv(path,index=False,float_format='%.17g',compression='gzip')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def blocks(year):
 return [(f'{y}Q{q}',f'{y}-{3*q-2:02d}-01',(pd.Timestamp(y,3*q-2,1)+pd.offsets.QuarterBegin(startingMonth=1)).strftime('%Y-%m-%d')) for y in range(2015,year) for q in range(1,5)]+[(str(year),f'{year}-01-01',f'{year+1}-01-01')]
def read(year):
 q=pd.read_parquet(SOURCE,columns=['ticker','date','rv'],filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<=',pd.Timestamp(year,12,31))])
 q=q.loc[q.ticker.isin(NAMES)].sort_values(['ticker','date']).reset_index(drop=True)
 h=hashlib.sha256(pd.util.hash_pandas_object(q,index=False).to_numpy().tobytes()).hexdigest();assert (len(q),h)==EXPECT[year]
 assert not q.duplicated(['ticker','date']).any() and not q.isna().any().any() and np.isfinite(q.rv).all() and q.rv.ge(0).all() and set(q.ticker)==set(NAMES)
 assert q.date.min()==pd.Timestamp('2014-06-09') and q.date.le(pd.Timestamp(year,12,31)).all()
 return q,dict(end=f'{year}-12-31',rows=len(q),sha256=h)
def main():
 assert sys.argv[1:]==['--early-only']
 assert subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()=='gl3-v-gibrid'
 card=ROOT/'docs/plany/gibrid/g006/reserve/R14.md';assert card.read_bytes()==subprocess.check_output(['git','show','344fbcaa6:docs/plany/gibrid/g006/reserve/R14.md'],cwd=ROOT)
 gate=subprocess.run([sys.executable,'-B','-W','error',str(HERE/'synthetic.py')],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);(HERE/'SYNTHETIC_GATE.log').write_text(gate.stdout);assert gate.returncode==0
 out=HERE/'own0';out.mkdir(exist_ok=False);write(out/'code_SHA.csv.gz',[dict(path=p.name,sha256=sha(p)) for p in sorted(HERE.glob('*.py'))])
 sources=[];allsets={};ledger=[];allmarks={};panelsha=[]
 for year in (2016,2018):
  raw,meta=read(year);sources.append(meta);allsets[year]=raw
  if year==2018:assert raw.loc[raw.date.le('2016-12-31')].reset_index(drop=True).equals(allsets[2016])
  branch=f'E{year}';axes={};hist={}
  for name in NAMES:
   q=raw.loc[raw.ticker.eq(name)];dates=q.date.dt.strftime('%Y-%m-%d').to_numpy();ys=[Q(float(x)) for x in q.rv];axes[name]=(dates,ys)
   hist[name]=[at(dates,ys,name,s) for s in dates]
  write(out/f'{branch}_source.csv.gz',[meta]);allmarks[branch]={}
  for block,cut,stop in blocks(year):
   print('POLICY',branch,block,flush=True);rows=[];forecast=[];codes=[];mu=[];params=[];support=[];certificate=[]
   for name in NAMES:
    dates,ys=axes[name];rr=hist[name]
    ix=[j for j,r in enumerate(rr) if r['ok'] and j+22<len(dates) and dates[j+22]<cut and not(name=='IRAO' and dates[j+22]==BREAK)]
    model=fit([rr[j] for j in ix],[ys[j+22] for j in ix]);base=dict(branch=branch,block=block,h=22,ticker=name)
    support.append(dict(base,n=len(ix),first=dates[ix[0]+22] if ix else None,last=dates[ix[-1]+22] if ix else None))
    for rule,c in model['models'].items():
     indices=cols(rule);t={k:c['theta'][i] for i,k in enumerate(c['use'])};v={k:model['gram'][k][k]/model['n'] for k in indices}
     params.append(dict(base,rule=rule,n=model['n'],intercept=float(c['ym']),**{f'theta{i}':float(t.get(k,Q())) for i,k in enumerate(indices)},**{f'avg{i}':float(c['avg'][k]) for i,k in enumerate(indices)},**{f'var{i}':float(v[k]) for i,k in enumerate(indices)}))
     certificate.append(dict(base,rule=rule,precision=c['precision'],radius=str(c['radius']),residual=str(c['residual']),lambda_lower=str(22*min(v[k] for k in c['use'])) if c['use'] else '0'))
    for j,s in enumerate(dates):
     if not cut<=s<stop:continue
     rec=rr[j];pred=predict(model,rec);key=dict(base,date=s)
     forecast.append(dict(key,**{r:float(pred['levels'][r]) for r in RULES}));mu.append(dict(key,**{r:float(pred['mu'][r]) for r in MODELS}))
     codes.append(dict(key,**pred['codes'],active=int(pred['active']),g=rec['g'],**{f'z{k+1}':rec['z'][k] for k in range(3)},**{f't{k+1}':rec['t'][k] for k in range(3)},**{f'E{w}_back':rec['backs'][k] for k,w in enumerate(WIDTHS)}))
     rows.append(dict(rec,**pred,**key,j=j,variation=model.get('variation',defaultdict(bool))))
   # Freeze every action before joining labels. All CSVs compressed, no large cache.
   stem=f'{branch}_{block}'
   for name,records in [('forecasts',forecast),('codes',codes),('mu',mu),('params',params),('support',support),('certificates',certificate)]:
    path=out/f'{stem}_{name}.csv.gz';write(path,records);panelsha.append(dict(branch=branch,block=block,file=path.name,sha256=sha(path)))
   print('FROZEN',stem,len(rows),flush=True);labels=[]
   for r in rows:
    dates,ys=axes[r['ticker']];j=r['j'];tp=dates[j+22] if j+22<len(dates) else None
    status='beyond_prefix' if tp is None else 'outside' if not cut<=tp<stop else 'zero' if ys[j+22]==0 else 'ok'
    y=ys[j+22] if status in ('ok','zero') else None
    r.update(tp=tp,Y=y,status=status,quarter=r['date'][:4]+'Q'+str((int(r['date'][5:7])-1)//3+1))
    labels.append(dict(branch=branch,block=block,h=22,ticker=r['ticker'],date=r['date'],tp=tp,rv=float(y) if y is not None else None,status=status))
   write(out/f'{stem}_labels.csv.gz',labels)
   ll,dd,marks=assess(rows,block in ('2016','2018'));allmarks[branch][block]=marks
   ledger.extend(dict(branch=branch,block=block,h=22,full_openings=0,test2019_openings=0,**v) for v in ll)
   write(out/f'{stem}_dates.csv.gz',dd);write(out/f'{stem}_ledger.csv.gz',ll)
   print('SCORED',stem,len(ll),flush=True)
 write(out/'source_SHA.csv.gz',sources);write(out/'frozen_SHA.csv.gz',panelsha);write(out/'R14_EARLY_LEDGER.csv.gz',ledger);write(out/'decision.csv.gz',decisions(allmarks))
 assert len(ledger)==1386 and sum(v['attempts'] for v in ledger)==450
 for block,cut,stop in blocks(2016)[:4]:
  for part in ('forecasts','codes','mu','labels','ledger'):
   a=pd.read_csv(out/f'E2016_{block}_{part}.csv.gz',dtype=str,keep_default_na=False).drop(columns=['branch'],errors='ignore')
   b=pd.read_csv(out/f'E2018_{block}_{part}.csv.gz',dtype=str,keep_default_na=False).drop(columns=['branch'],errors='ignore');assert a.equals(b),(block,part)
 write(out/'manifest.csv.gz',[dict(file=p.name,sha256=sha(p)) for p in sorted(out.glob('*.gz')) if p.name!='manifest.csv.gz'])
 print('OWN FROZEN COMPLETE1386/450',flush=True)
if __name__=='__main__':
 try:main()
 except BaseException:
  (HERE/'STOP_INITIAL.txt').write_text(traceback.format_exc());raise
