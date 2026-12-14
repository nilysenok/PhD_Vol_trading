"""Evaluation-only R7 statistics on forecasts frozen without target facts."""
from pathlib import Path
from decimal import Decimal,localcontext
import json,hashlib
import pandas as pd
from independent import RULES,PREC
from decomposition import parts,add_mean
HERE=Path(__file__).resolve().parent;PAIRS=['V_I','I_N','V_N','V_A','N_A','Xmean_A','A_B','A_C','B_C'];ZERO=Decimal('1e-55')
def sg(x):return 0 if abs(x)<=ZERO else int(x>0)-int(x<0)
def load():
 frozen=HERE/'FORECAST_FROZEN.csv.gz';meta=json.loads((HERE/'FREEZE.json').read_text());assert hashlib.sha256(frozen.read_bytes()).hexdigest()==meta['sha256'] and not any(c in meta['columns'] for c in ['tp','rv']);p=pd.read_csv(frozen,dtype=str);p.date=pd.to_datetime(p.date);p.quarter=p.quarter.map(int)
 for c in ['F','G']:p[c]=p[c].map(float)
 for c in ['a','lower','upper']+[f'{s}_{r}' for s in ['raw','clip'] for r in RULES]:p[c]=p[c].map(Decimal)
 facts=pd.read_csv(HERE/'FACTS.csv',parse_dates=['date','tp'],float_precision='round_trip');assert (HERE/'FACTS.csv').stat().st_mtime>=frozen.stat().st_mtime;return p.merge(facts,on=['ticker','date'],validate='many_to_one')

def aggregate(p):
 scores=[];contrasts=[];concentration=[]
 with localcontext() as ctx:
  ctx.prec=PREC
  for anchor in ['K14','K11']:
   for scale in ['raw','clip']:
    for quarter in [0,2,3,4]:
     frame=p.loc[p.anchor.eq(anchor)&(p.quarter.eq(quarter) if quarter else True)].copy().reset_index(drop=True);counts=frame.groupby('ticker').size().to_dict();assert len(counts)==17;weights=[Decimal(1)/(17*counts[t]) for t in frame.ticker];decomp=parts(frame,{r:frame[f'{scale}_{r}'].to_list() for r in RULES},weights);add_mean(decomp,[f'X{k:02}' for k in range(1,17)])
     for rule,values in decomp.items():
      row=dict(anchor=anchor,scale=scale,quarter=quarter,rule=rule);row.update({part:sum((w*v for w,v in zip(weights,array)),Decimal(0)) for part,array in values.items()});assert abs(row['total']-row['day']-row['within'])<=ZERO*max(1,abs(row['total']));scores.append(row)
     for pair in PAIRS:
      left,right=pair.split('_')
      for part in ['total','day','within']:
       delta=[x-y for x,y in zip(decomp[left][part],decomp[right][part])]
       if pair=='Xmean_A':delta=[sum((decomp[f'X{k:02}'][part][i]-decomp['A'][part][i] for k in range(1,17)),Decimal(0))/16 for i in range(len(frame))]
       gain=sum((w*v for w,v in zip(weights,delta)),Decimal(0));contrasts.append(dict(anchor=anchor,scale=scale,quarter=quarter,contrast=pair,part=part,ticker='M17',gain=gain))
       for ticker,ix in frame.groupby('ticker').indices.items():contrasts.append(dict(anchor=anchor,scale=scale,quarter=quarter,contrast=pair,part=part,ticker=ticker,gain=sum((delta[i] for i in ix),Decimal(0))/len(ix)))
       if quarter==0 and part=='total':
        dates=[sum((weights[i]*delta[i] for i in ix),Decimal(0)) for ix in frame.groupby('tp').indices.values()];den=sum((abs(v) for v in dates),Decimal(0));concentration.append(dict(anchor=anchor,scale=scale,quarter=0,contrast=pair,part='total',top_share=max(abs(v) for v in dates)/den if den else Decimal(0),sum_abs=den))
     print('DECOMPOSITION PASS',anchor,scale,quarter,'rows',len(frame),flush=True)
  c=pd.DataFrame(contrasts);projection=[]
  raw=c.loc[c.scale.eq('raw')].set_index(['anchor','quarter','contrast','part','ticker']).gain;clip=c.loc[c.scale.eq('clip')].set_index(['anchor','quarter','contrast','part','ticker']).gain
  for key in raw.index:projection.append(dict(zip(['anchor','quarter','contrast','part','ticker'],key),delta=clip.loc[key]-raw.loc[key]))
 return pd.DataFrame(scores),c,pd.DataFrame(projection),pd.DataFrame(concentration)

def criteria(c,checks):
 test=[];hyp=[];requirements={'A':[('V_A','total'),('V_A','within'),('Xmean_A','total'),('Xmean_A','within')],'B':[('A_B','total')],'C':[('A_C','total')],'increment':[('N_A','total')]}
 for anchor in ['K14','K11']:
  for scale in ['raw','clip']:
   for contrast in PAIRS:
    for part in ['total','day','within']:
     hypothesis=next((group for group,req in requirements.items() if (contrast,part) in req),'diagnostic');x=c.loc[c.anchor.eq(anchor)&c.scale.eq(scale)&c.contrast.eq(contrast)&c.part.eq(part)];gain=x.loc[x.quarter.eq(0)&x.ticker.eq('M17'),'gain'].iloc[0];quarters=sum(sg(v)>0 for v in x.loc[x.quarter.ne(0)&x.ticker.eq('M17'),'gain']);names=sum(sg(v)>0 for v in x.loc[x.quarter.eq(0)&x.ticker.ne('M17'),'gain']);test.append(dict(hypothesis=hypothesis,anchor=anchor,scale=scale,contrast=contrast,part=part,gain=gain,quarters=quarters,names=names,passed=sg(gain)>0 and quarters>=2 and names>=9))
 t=pd.DataFrame(test)
 for hypothesis in requirements:
  for anchor in ['K14','K11','both']:
   selected=t.loc[t.hypothesis.eq(hypothesis)&(t.anchor.eq(anchor) if anchor!='both' else True)];support=all(r['T']>0 for r in checks if anchor=='both' or r['anchor']==anchor);hyp.append(dict(hypothesis=hypothesis,anchor=anchor,supported=support,passed=support and selected.passed.all()))
 return t,pd.DataFrame(hyp)

def main():
 p=load();s,c,projection,concentration=aggregate(p)
 for name,frame in [('SCORES',s),('CONTRASTS',c),('PROJECTION',projection),('CONCENTRATION',concentration)]:frame.to_csv(HERE/f'{name}.csv',index=False)
 checks=json.loads((HERE/'SOLVER.json').read_text());t,h=criteria(c,checks);t.to_csv(HERE/'TESTS.csv',index=False);h.to_csv(HERE/'HYPOTHESES.csv',index=False);print(h.to_string(index=False),flush=True)
if __name__=='__main__':main()
