"""Independent second A assembly from all 3 paired rows, registered certificate only."""
from fractions import Fraction as Q
import pandas as pd
from kernel import *
from run import read as source,blocks,write,HERE
from certify_author import integer_weights
OWN=HERE/'own3';AUTHOR=HERE.parents[1]/'reserve/r15a/out'
def main():
 assert (OWN/'manifest.csv.gz').is_file()
 C=pd.read_csv(AUTHOR/'certificates.csv.gz',dtype=str,keep_default_na=False).set_index(['branch','block','ticker','rule']);checks=[];D=2**320
 for year in (2016,2018):
  raw,_=source(year);branch=f'E{year}';hist={};axes={}
  for name in NAMES:
   data=raw[raw.ticker.eq(name)];dates=data.date.dt.strftime('%Y-%m-%d').to_numpy();Y=[Q(float(x)) for x in data.rv];axes[name]=(dates,Y);hist[name]=[at(dates,Y,name,s) for s in dates]
  for block,cut,stop in blocks(year):
   for name in NAMES:
    dates,Y=axes[name];rr=hist[name];idx=[i for i,r in enumerate(rr) if r['ok'] and i+22<len(dates) and dates[i+22]<cut and not(name=='IRAO' and dates[i+22]==r14.BREAK)];n=len(idx);prices=[rr[i]['E'] for i in idx];c=C.loc[branch,block,name,'A'];unit=int(c.unit);keep=list(map(int,c.keep.split()))
    edges=[(1/e[k]-1/e[j])**2 for e in prices for j,k in ((0,1),(0,2),(1,2))]
    if not any(edges):raise ArithmeticError('zero kappa requires explicit W stack witness')
    ep,eu=integer_weights(edges,D,mass=n);width=3*max(b-a for a,b in zip(ep,eu));assert width==int(c.stack_error)
    sp=[sum(ep[3*i:3*i+3]) for i in range(n)];su=[sum(eu[3*i:3*i+3]) for i in range(n)];assert max(b-a for a,b in zip(sp,su))<=width
    pp,pu=integer_weights([components(e)[2] for e in prices],D);e=max(b-a for a,b in zip(pp,pu));assert e==int(c.error)
    U=[[int(unit*x) for x in rr[i]['W']]+[int(unit*Y[i+22])] for i in idx];cols=list(zip(*U));M=[max(map(abs,col)) for col in cols];s1=[sum(p*x for p,x in zip(pp,col)) for col in cols];s2=[sum(p*x for p,x in zip(sp,col)) for col in cols]
    for j in (*keep,22):assert abs(s1[j]-s2[j])<=n*(e+width)*M[j]
    bound=n**3*(e*(3*D+e)+width*(3*D+width))
    for j in keep:
     for k in (*[k for k in keep if k>=j],22):
      first=n*n*D*sum(p*x*y for p,x,y in zip(pp,cols[j],cols[k]))-n*s1[j]*s1[k]
      second=n*n*D*sum(p*x*y for p,x,y in zip(sp,cols[j],cols[k]))-n*s2[j]*s2[k]
      assert abs(first-second)<=bound*M[j]*M[k]
    checks.append(dict(branch=branch,block=block,h=22,ticker=name,n=n,stack_error=width,edge_count=3*n,all_three_pairs=True,centers_in_bounds=True,matrices_in_bounds=True))
   print('STACK CERTIFIED',branch,block,flush=True)
 write(OWN/'stack_certificate_checks.csv.gz',checks);assert len(checks)==306
 print('PASS306second A assemblies, stack_error and all augmented centers/matrices',flush=True)
if __name__=='__main__':main()
