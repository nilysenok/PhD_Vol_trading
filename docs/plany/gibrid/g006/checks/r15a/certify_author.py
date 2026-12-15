"""Independent integer proof reconstruction from R15A NUMERICS, no author code."""
from fractions import Fraction as Q
from pathlib import Path
import math,pandas as pd
from kernel import *
from run import read as source,blocks,write,HERE
OWN=HERE/'own3';AUTHOR=HERE.parents[1]/'reserve/r15a/out'

def integer_weights(raw,D,mass=None):
 n=len(raw);mass=n if mass is None else mass
 if not any(raw):raise ValueError('zero raw measure requires W fallback')
 peak=max(raw);a=[(D*x/peak).numerator//(D*x/peak).denominator for x in raw];b=[-(-(D*x/peak).numerator//(D*x/peak).denominator) for x in raw]
 lo=sum(a);hi=sum(b);assert lo>0
 p=[mass*D*x//hi for x in a];u=[-(-mass*D*x//lo) for x in b]
 return p,u

def main():
 assert (OWN/'manifest.csv.gz').is_file()
 C=pd.read_csv(AUTHOR/'certificates.csv.gz',dtype=str,keep_default_na=False).set_index(['branch','block','ticker','rule']);R=pd.read_csv(AUTHOR/'rounding.csv.gz',dtype=str).set_index(['branch','block','ticker','date']);result=[];rounds=[]
 for year in (2016,2018):
  raw,_=source(year);branch=f'E{year}';hist={};axes={}
  for name in NAMES:
   data=raw[raw.ticker.eq(name)];dates=data.date.dt.strftime('%Y-%m-%d').to_numpy();Y=[Q(float(x)) for x in data.rv];axes[name]=(dates,Y);hist[name]=[at(dates,Y,name,s) for s in dates]
  for block,cut,stop in blocks(year):
   mu=pd.read_csv(OWN/f'{branch}_{block}_mu.csv.gz',float_precision='round_trip').set_index(['ticker','date']);codes=pd.read_csv(OWN/f'{branch}_{block}_codes.csv.gz').set_index(['ticker','date']);count={'bound':0,'fallback':0}
   for name in NAMES:
    dates,Y=axes[name];rr=hist[name];idx=[i for i,r in enumerate(rr) if r['ok'] and i+22<len(dates) and dates[i+22]<cut and not(name=='IRAO' and dates[i+22]==r14.BREAK)];X=[rr[i]['W'] for i in idx];y=[Y[i+22] for i in idx];n=len(idx);prices=[rr[i]['E'] for i in idx]
    unit=math.lcm(*(x.denominator for row in X for x in row),*(v.denominator for v in y));U=[[int(unit*x) for x in row]+[int(unit*v)] for row,v in zip(X,y)];columns=[list(v) for v in zip(*U)];sums=[sum(c) for c in columns];G=[n*sum(x*x for x in col)-ss*ss for col,ss in zip(columns,sums)];keep=[j for j in range(22) if G[j]];M=[max(map(abs,col)) for col in columns]
    D=2**320;rawq=[components(e) for e in prices];P={'W':[D]*n};H={'W':[D]*n}
    P['L'],H['L']=integer_weights([q[0] for q in rawq],D)
    if all(q[2]==0 for q in rawq):
     for rule in ('R','A','H'):P[rule]=P['W'];H[rule]=H['W']
    else:
     for rule,k in [('R',1),('A',2)]:P[rule],H[rule]=integer_weights([q[k] for q in rawq],D)
     P['H']=[(a+b)//2 for a,b in zip(P['L'],P['R'])];H['H']=[-(-(a+b)//2) for a,b in zip(H['L'],H['R'])]
    proof={}
    for rule in MODELS:
     row=C.loc[branch,block,name,rule];assert int(row.unit)==unit and int(row.weight_grid)==320 and list(map(int,row.keep.split()))==keep and row.exact=='0'
     grid=int(row.grid);J=2**grid;v=list(map(int,row.coefficients.split()));assert len(v)==len(keep);p=P[rule];e=max(b-a for a,b in zip(p,H[rule]));assert e==int(row.error)
     s=[sum(pi*x for pi,x in zip(p,col)) for col in columns]
     A=[[n*n*D*sum(pi*x*z for pi,x,z in zip(p,columns[j],columns[k]))-n*s[j]*s[k]+(22*D*D*G[j] if j==k else 0) for k in keep] for j in keep]
     b=[n*n*D*sum(pi*x*z for pi,x,z in zip(p,columns[j],columns[22]))-n*s[j]*s[22] for j in keep]
     eps=n**3*e*(3*D+e);B=M[22]*J+sum(M[j]*abs(value) for j,value in zip(keep,v));rho=sum(abs(sum(a*z for a,z in zip(line,v))-J*bi) for line,bi in zip(A,b))+eps*B*sum(M[j] for j in keep);lower=22*D*D*min((G[j] for j in keep),default=1);radius=-(-rho//lower)
     assert tuple(map(int,[row.res_l1,row.lower,row.radius]))==(rho,lower,radius),(branch,block,name,rule)
     Ei=[n*D*(J*u[22]-sum(u[j]*value for j,value in zip(keep,v)))-(J*s[22]-sum(s[j]*value for j,value in zip(keep,v))) for u in U]
     error=abs(sum(pi*value for pi,value in zip(p,Ei)));bound=e*sum(map(abs,Ei))+n*D*n*e*B
     assert (error,bound)==(int(row.intercept_error),int(row.intercept_bound)) and error<=bound
     proof[rule]=(J,v,s,e,B,radius);result.append(dict(branch=branch,block=block,h=22,ticker=name,rule=rule,n=n,unit_exact=True,weights_exact=True,error_exact=True,residual_exact=True,lower_exact=True,radius_exact=True,intercept_exact=True))
    for i,date in enumerate(dates):
     if not cut<=date<stop:continue
     for rule,(J,v,s,e,B,radius) in proof.items():
      reported=R.loc[branch,block,name,date][rule]
      if not codes.loc[name,date][f'active{rule}'] and reported=='fallback':count['fallback']+=1;continue
      assert reported=='bound',(branch,block,name,date,rule,reported)
      a=[n*D*unit*x-s[j] for j,x in enumerate(rr[i]['W']) if j in keep];num=J*s[22]+sum(ai*vi for ai,vi in zip(a,v));error=n*e*B+radius*sum(abs(ai)+n*e*M[j] for ai,j in zip(a,keep));den=n*D*unit*J
      lo,hi=max(Q(),(num-error)/den),max(Q(),(num+error)/den);assert float(lo)==float(hi)==float(mu.loc[name,date][rule]),(branch,block,name,date,rule)
      count['bound']+=1
   rounds.append(dict(branch=branch,block=block,**count));print('AUTHOR CERTIFIED',branch,block,count,flush=True)
 write(OWN/'author_certificate_checks.csv.gz',result);write(OWN/'author_rounding_checks.csv.gz',rounds)
 assert len(result)==1530 and sum(v['bound']+v['fallback'] for v in rounds)==128250
 print('PASS1530integer residual/lower/radius/intercept certificates and128250rounding assignments',flush=True)
if __name__=='__main__':main()
