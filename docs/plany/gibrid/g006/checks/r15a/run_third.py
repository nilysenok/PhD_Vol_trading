"""Independent R15A early driver. No access without explicit CLI approval and synthetic gate."""
from pathlib import Path
from fractions import Fraction as Q
import hashlib,subprocess,sys,traceback
import numpy as np,pandas as pd
from kernel import *
from scoring import assess,decisions
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[5]
SOURCE=ROOT.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
EXPECT={2016:(10955,'48325848f8399749a098964691f3421272fc8c29a538f0cc36ec734f0b33349b'),2018:(19557,'71bbd0acf16fd2126d45a5dc49c3e55e82143ac5e2a34c8a935e045fbf8e1ebc')}
BREAK=r14.BREAK

def write(path,rows):pd.DataFrame(rows).to_csv(path,index=False,float_format='%.17g',compression='gzip')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def blocks(year):return [(f'{y}Q{q}',f'{y}-{3*q-2:02d}-01',(pd.Timestamp(y,3*q-2,1)+pd.offsets.QuarterBegin(startingMonth=1)).strftime('%Y-%m-%d')) for y in range(2015,year) for q in range(1,5)]+[(str(year),f'{year}-01-01',f'{year+1}-01-01')]
def read(year):
 q=pd.read_parquet(SOURCE,columns=['ticker','date','rv'],filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<=',pd.Timestamp(year,12,31))]);q=q.loc[q.ticker.isin(NAMES)].sort_values(['ticker','date']).reset_index(drop=True)
 digest=hashlib.sha256(pd.util.hash_pandas_object(q,index=False).to_numpy().tobytes()).hexdigest();assert (len(q),digest)==EXPECT[year]
 assert not q.duplicated(['ticker','date']).any() and not q.isna().any().any() and np.isfinite(q.rv).all() and q.rv.ge(0).all() and set(q.ticker)==set(NAMES)
 return q,dict(end=f'{year}-12-31',rows=len(q),sha256=digest)

def main():
 assert sys.argv[1:]==['--approved-early-r15a']
 assert subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()=='gl3-v-gibrid'
 card=ROOT/'docs/plany/gibrid/g006/reserve/R15A.md';assert card.read_bytes()==subprocess.check_output(['git','show','b9438b591:docs/plany/gibrid/g006/reserve/R15A.md'],cwd=ROOT)
 gate=subprocess.run([sys.executable,'-B','-W','error',str(HERE/'synthetic.py')],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);(HERE/'SYNTHETIC_GATE.log').write_text(gate.stdout);assert gate.returncode==0
 out=HERE/'own2';out.mkdir(exist_ok=False);write(out/'code_SHA.csv.gz',[dict(path=p.name,sha256=sha(p)) for p in sorted(HERE.glob('*.py'))]);sets={};ledger=[];marks={};frozen=[];sources=[]
 for year in (2016,2018):
  raw,meta=read(year);sets[year]=raw;sources.append(meta)
  if year==2018:assert raw.loc[raw.date.le('2016-12-31')].reset_index(drop=True).equals(sets[2016])
  branch=f'E{year}';hist={};axes={};marks[branch]={}
  for name in NAMES:
   data=raw.loc[raw.ticker.eq(name)];dates=data.date.dt.strftime('%Y-%m-%d').to_numpy();ys=[Q(float(x)) for x in data.rv];axes[name]=(dates,ys);hist[name]=[at(dates,ys,name,s) for s in dates]
  for block,cut,stop in blocks(year):
   print('POLICY',branch,block,flush=True);forecasts=[];codes=[];mu=[];params=[];support=[];weightrows=[];matrix=[];certs=[];rows=[]
   for name in NAMES:
    dates,Y=axes[name];rr=hist[name];ix=[i for i,r in enumerate(rr) if r['ok'] and i+22<len(dates) and dates[i+22]<cut and not(name=='IRAO' and dates[i+22]==BREAK)];fitmodel=fit([rr[i] for i in ix],[Y[i+22] for i in ix]);base=dict(branch=branch,block=block,h=22,ticker=name)
    if len(ix)>=22:
     for rule,c in fitmodel['models'].items():
      theta={k:c['theta'][j] for j,k in enumerate(c['keep'])};params.append(dict(base,rule=rule,n=len(ix),intercept=float(c['ybar']),**{f'theta{j}':float(theta.get(j,Q())) for j in range(22)},**{f'avg{j}':float(c['xbar'][j]) for j in range(22)},**{f'var{j}':float(c['variance'][j]) for j in range(22)}))
      for j,pos in enumerate(c['keep']):
       for k,col in enumerate(c['keep'][j:],j):matrix.append(dict(base,rule=rule,j=pos,k=col,value=float(c['A'][j][k])))
       matrix.append(dict(base,rule=rule,j=pos,k=22,value=float(c['b'][j])))
      d=diagnostics(fitmodel['weights'][rule],[rr[i]['g'] for i in ix]);support.append(dict(base,rule=rule,**{k:float(v) if isinstance(v,(Q,RationalView)) else v for k,v in d.items()},reason=fitmodel['reasons'][rule]))
      certs.append(dict(base,rule=rule,n=len(ix),precision=c['precision'],grid=c['grid'],integer_residual=str(c['integer_residual']),lower_int=str(c['lower_int']),integer_radius=str(c['integer_radius']),keep=' '.join(map(str,c['keep'])),coefficients=' '.join(map(str,c['integer_coeff']))))
     for j,i in enumerate(ix):weightrows.append(dict(base,date=dates[i],tp=dates[i+22],g=rr[i]['g'],**{rule:float(w[j]) for rule,w in fitmodel['weights'].items()}))
    else:
     for rule in MODELS:support.append(dict(base,rule=rule,n=len(ix),reason='n_lt22'))
    for i,date in enumerate(dates):
     if not cut<=date<stop:continue
     pred=predict(fitmodel,rr[i]);key=dict(base,date=date);forecasts.append(dict(key,**{r:float(pred['levels'][r]) for r in RULES}));mu.append(dict(key,**{r:float(pred['mu'][r]) for r in MODELS}));codes.append(dict(key,**pred['codes'],**{f'active{r}':int(v) for r,v in pred['active'].items()},**{f'diff{r}':int(v) for r,v in pred['different'].items()},g=rr[i]['g']))
     rows.append(dict(rr[i],**key,**pred,j=i))
   stem=f'{branch}_{block}'
   for part,records in [('forecasts',forecasts),('codes',codes),('mu',mu),('params',params),('support',support),('weights',weightrows),('matrix',matrix),('certificates',certs)]:
    path=out/f'{stem}_{part}.csv.gz';write(path,records);frozen.append(dict(branch=branch,block=block,file=path.name,sha256=sha(path)))
   print('FROZEN',stem,len(rows),flush=True);labels=[]
   for row in rows:
    dates,Y=axes[row['ticker']];i=row['j'];tp=dates[i+22] if i+22<len(dates) else None;status='prefix' if tp is None else 'outside' if not cut<=tp<stop else 'zero' if Y[i+22]==0 else 'ok';y=Y[i+22] if status in ('ok','zero') else None
    row.update(tp=tp,Y=y,status=status,quarter=row['date'][:4]+'Q'+str((int(row['date'][5:7])-1)//3+1));labels.append(dict(branch=branch,block=block,h=22,ticker=row['ticker'],date=row['date'],tp=tp,y=float(y) if y is not None else None,status=status))
   write(out/f'{stem}_labels.csv.gz',labels);ll,dd,mm=assess(rows,block in ('2016','2018'));marks[branch][block]=mm
   ledger.extend(dict(branch=branch,block=block,h=22,full_openings=0,test2019_openings=0,**v) for v in ll);write(out/f'{stem}_ledger.csv.gz',ll);write(out/f'{stem}_dates.csv.gz',dd);print('SCORED',stem,len(ll),flush=True)
 write(out/'source_SHA.csv.gz',sources);write(out/'frozen_SHA.csv.gz',frozen);write(out/'R15A_EARLY_LEDGER.csv.gz',ledger);write(out/'verdict.csv.gz',decisions(marks));assert len(ledger)==858 and sum(r['attempts'] for r in ledger)==234
 for block,cut,stop in blocks(2016)[:4]:
  for part in ('forecasts','codes','mu','labels','ledger'):
   a=pd.read_csv(out/f'E2016_{block}_{part}.csv.gz',dtype=str,keep_default_na=False).drop(columns=['branch'],errors='ignore');b=pd.read_csv(out/f'E2018_{block}_{part}.csv.gz',dtype=str,keep_default_na=False).drop(columns=['branch'],errors='ignore');assert a.equals(b),(block,part)
 write(out/'manifest.csv.gz',[dict(file=p.name,sha256=sha(p)) for p in sorted(out.glob('*.gz')) if p.name!='manifest.csv.gz']);print('OWN FROZEN COMPLETE858/234',flush=True)
if __name__=='__main__':
 try:main()
 except BaseException:
  path=HERE/'STOP_THIRD.txt';assert not path.exists();path.write_text(traceback.format_exc());raise
