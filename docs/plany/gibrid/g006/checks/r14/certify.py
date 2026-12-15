"""Independent reconstruction of integer residual certificates; no author code."""
from fractions import Fraction as Q
from collections import defaultdict
import math,pandas as pd,numpy as np
from kernel import *
from run import read,blocks,write,HERE
OWN=HERE/'own0';AUTHOR=HERE.parents[1]/'reserve/r14/out'
def main():
 assert (OWN/'manifest.csv.gz').is_file()
 cert=pd.read_csv(AUTHOR/'certificates.csv.gz',dtype=str,keep_default_na=False).set_index(['branch','block','ticker','rule']);rnd=pd.read_csv(AUTHOR/'rounding.csv.gz',dtype=str).set_index(['branch','block','ticker','date']);checks=[];rounds=[]
 for year in (2016,2018):
  raw,_=read(year);branch=f'E{year}';hist={};axes={}
  for name in NAMES:
   data=raw.loc[raw.ticker.eq(name)];dates=data.date.dt.strftime('%Y-%m-%d').to_numpy();ys=[Q(float(x)) for x in data.rv];axes[name]=(dates,ys);hist[name]=[at(dates,ys,name,s) for s in dates]
  for block,cut,stop in blocks(year):
   mu=pd.read_csv(OWN/f'{branch}_{block}_mu.csv.gz',float_precision='round_trip').set_index(['ticker','date']);cc=pd.read_csv(OWN/f'{branch}_{block}_codes.csv.gz').set_index(['ticker','date']);counts=defaultdict(int)
   for name in NAMES:
    dates,ys=axes[name];rr=hist[name];ix=[j for j,r in enumerate(rr) if r['ok'] and j+22<len(dates) and dates[j+22]<cut and not(name=='IRAO' and dates[j+22]==BREAK)];tr=[rr[j] for j in ix];y=[ys[j+22] for j in ix];n=len(tr)
    means={};variation={}
    for typ in ('z','t'):
     for k in range(3):
      for g in (-1,1):
       v=[Q(r[typ][k]) for r in tr if r['g']==g];means[typ,k,g]=sum(v,Q())/len(v) if v else Q();variation[typ,k,g]=len(set(v))>=2
    rows=[design(r,means,variation) for r in tr];den=[];u=[];s=[]
    for k in range(34):
     d=math.lcm(*(r[k].denominator for r in rows));col=[int(r[k]*d) for r in rows];den.append(d);u.append(col);s.append(sum(col))
    dy=math.lcm(*(v.denominator for v in y));Y=[int(v*dy) for v in y];sy=sum(Y)
    G=[[n*sum(x*y for x,y in zip(u[k],u[l]))-s[k]*s[l] for l in range(34)] for k in range(34)]
    gy=[n*sum(x*y for x,y in zip(u[k],Y))-s[k]*sy for k in range(34)];certs={}
    for rule in MODELS:
     r=cert.loc[branch,block,name,rule];keep=[k for k in cols(rule) if G[k][k]>0];assert list(map(int,r['keep'].split()))==keep
     grid=int(r.grid);assert grid==240;scale=2**grid;v=list(map(int,r.coefficients.split()));assert len(v)==len(keep)
     A=[[n*G[k][l]+(22*G[k][k] if k==l else 0) for l in keep] for k in keep];b=[n*gy[k] for k in keep]
     rho=sum(abs(sum(a*x for a,x in zip(arow,v))-scale*bi) for arow,bi in zip(A,b));lower=22*min(G[k][k] for k in keep) if keep else 0
     radius=-(-rho//lower) if lower else 0
     assert (rho,lower,radius)==tuple(int(r[c]) for c in ('res_l1','lower','radius')),(branch,block,name,rule)
     certs[rule]=(keep,v,scale,radius)
     checks.append(dict(branch=branch,block=block,h=22,ticker=name,rule=rule,n=n,keep=len(keep),grid=grid,residual_exact=True,lower_exact=True,radius_exact=True))
    for j,date in enumerate(dates):
     if not cut<=date<stop:continue
     active=bool(cc.loc[name,date]['active']);record=rnd.loc[branch,block,name,date]
     if not active:
      assert all(record[r]=='fallback' for r in MODELS);counts['fallback']+=len(MODELS);continue
     row=design(rr[j],means,variation);uu=[n*d*x-ss for d,x,ss in zip(den,row,s)];e=math.lcm(*(v.denominator for v in uu));kk=[int(v*e) for v in uu]
     for rule,(keep,v,scale,radius) in certs.items():
      num=e*sy*scale+sum(kk[k]*x for k,x in zip(keep,v));err=sum(abs(kk[k]) for k in keep)*radius;dd=n*e*dy*scale
      lo,hi=max(Q(),Q(num-err,dd)),max(Q(),Q(num+err,dd));low,high=float(lo),float(hi)
      assert record[rule]=='bound',('independent exact-solve check required',record[rule])
      assert low==high==float(mu.loc[name,date][rule]),(branch,block,name,date,rule)
      counts['bound']+=1
   rounds.append(dict(branch=branch,block=block,h=22,**counts));print('CERTIFIED',branch,block,dict(counts),flush=True)
 write(OWN/'certificate_reconstruction.csv.gz',checks);write(OWN/'rounding_reconstruction.csv.gz',rounds)
 assert len(checks)==3366 and sum(sum(v.get(k,0) for k in ('bound','fallback')) for v in rounds)==25650*11
 print('PASS3366exact integer residual/lambda/radius certificates and282150rounding assignments',flush=True)
if __name__=='__main__':main()
