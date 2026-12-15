"""Registered feature/variation/direction diagnostics, from own frozen actions."""
from pathlib import Path
from collections import Counter
from fractions import Fraction as Q
import math,numpy as np,pandas as pd
from kernel import *
from run import read,blocks,write,HERE
OWN=HERE/'own0'
def main():
 assert (OWN/'manifest.csv.gz').is_file(),'first finish independent freeze'
 features=[];flags=[];directions=[];weights=[]
 for year in (2016,2018):
  raw,_=read(year);branch=f'E{year}';hist={};axes={}
  for name in NAMES:
   data=raw.loc[raw.ticker.eq(name)];dates=data.date.dt.strftime('%Y-%m-%d').to_numpy();ys=[Q(float(x)) for x in data.rv];axes[name]=dates
   hist[name]=[at(dates,ys,name,s) for s in dates]
   for j,r in enumerate(hist[name]):
    features.append(dict(branch=branch,ticker=name,date=dates[j],u=dates[j-1] if j else '',g=r['g'],ok=int(r['ok']),drop_sign=r.get('m',0),**{f'E{w}':float(r['E'][k]) for k,w in enumerate(WIDTHS)},**{f'W{k}':float(v) for k,v in enumerate(r['W'] or [Q()]*22)},**{f'z{k+1}':r['z'][k] for k in range(3)},**{f't{k+1}':r['t'][k] for k in range(3)}))
  for block,cut,stop in blocks(year):
   stem=f'{branch}_{block}';params=pd.read_csv(OWN/f'{stem}_params.csv.gz',float_precision='round_trip');cert=pd.read_csv(OWN/f'{stem}_certificates.csv.gz',dtype=str);codes=pd.read_csv(OWN/f'{stem}_codes.csv.gz',dtype=str);labels=pd.read_csv(OWN/f'{stem}_labels.csv.gz',dtype=str,keep_default_na=False)
   counts=Counter(labels.loc[labels.status.eq('ok'),'ticker'])
   for row in labels.itertuples(index=False):weights.append(dict(branch=branch,block=block,h=22,ticker=row.ticker,date=row.date,num=int(row.status=='ok'),den=17*counts[row.ticker] if row.status=='ok' else 1))
   ncounts={k:0 for k in (1,2,3)};hits={k:0 for k in (1,2,3)}
   for name in NAMES:
    dates=axes[name];rr=hist[name]
    tr=[r for j,r in enumerate(rr) if r['ok'] and j+22<len(dates) and dates[j+22]<cut and not(name=='IRAO' and dates[j+22]==BREAK)]
    variation={(typ,k,g):len({r[typ][k] for r in tr if r['g']==g})>=2 for typ in ('z','t') for k in range(3) for g in (-1,1)}
    cc=codes.loc[codes.ticker.eq(name)].set_index('date');ll=labels.loc[labels.ticker.eq(name)].set_index('date')
    for j,r in enumerate(rr):
     date=dates[j]
     if not cut<=date<stop:continue
     active=cc.loc[date,'active']=='1';vv={f'v{typ}{k+1}':int(active and variation[typ,k,r['g']]) for typ in ('z','t') for k in range(3)}
     flags.append(dict(branch=branch,block=block,h=22,ticker=name,date=date,**vv))
     if ll.loc[date,'status']!='ok':continue
     for k in (1,2,3):
      if not vv[f'vz{k}']:continue
      p=params.loc[params.ticker.eq(name)&params.rule.eq(f'P{k}')].iloc[0];c=cert.loc[cert.ticker.eq(name)&cert.rule.eq(f'P{k}')].iloc[0];rad=Q(c.radius)
      a,b=float(p.theta22),float(p.theta23);lo=Q(math.nextafter(a,-math.inf))+r['g']*Q(math.nextafter(b,-math.inf if r['g']==1 else math.inf))-2*rad;hi=Q(math.nextafter(a,math.inf))+r['g']*Q(math.nextafter(b,math.inf if r['g']==1 else -math.inf))+2*rad
      if lo>0:sign=1
      elif hi<0:sign=-1
      elif a==b==0 and rad==0:sign=0
      else:raise ArithmeticError('unresolved registered direction sign')
      ncounts[k]+=1;hits[k]+=sign==(r['g'] if k!=2 else -r['g'])
   for k in (1,2,3):directions.append(dict(branch=branch,block=block,h=22,k=k,n=ncounts[k],hit=hits[k],fraction=hits[k]/ncounts[k] if ncounts[k] else None))
 write(OWN/'features_supplement.csv.gz',features);write(OWN/'variation_supplement.csv.gz',flags);write(OWN/'directions_supplement.csv.gz',directions);write(OWN/'weights_supplement.csv.gz',weights)
 print('SUPPLEMENT FROZEN',len(features),len(flags),len(directions),len(weights))
if __name__=='__main__':main()
