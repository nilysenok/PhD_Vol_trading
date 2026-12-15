from pre728 import source,D,P,repo,load,INPUT,hashlib,pd,frozen,subprocess
from core785 import *
card='docs/plany/gibrid/kartochki/K788_krug785.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','351417c05:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}785.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  u=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(u.iloc[:len(u)//2].reset_index(drop=True),u.iloc[len(u)//2:].reset_index(drop=True),check_exact=True)
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def view(z,j):return (*[a[j] for a in z[-1][:-1]],z[-1][-1])
def blocks():
 frozen('SYNTH785.txt');frozen('SYNTH728.txt')
 assert (D/'TEST785_0.txt').read_text().endswith('OK\n')
 path=P/'early_592/params.csv'
 assert hashlib.sha256(path.read_bytes()).hexdigest()=='c8a10cdd5ca888e238977e98e319dd30eb41708a410c341473fe4c385e8d5a0a'
 cols=['branch','block','ticker','start','qP','vP']
 tab=pd.read_csv(path,usecols=cols,dtype={'block':str},float_precision='round_trip').set_index(cols[:3]).sort_index()
 prev=load(D/'params592.csv').set_index(cols[:3]).sort_index()
 pd.testing.assert_frame_equal(tab[cols[3:]],prev[cols[3:]],rtol=1.e-9,atol=1.e-9)
 INPUT.clear()
 for br,year in [('full',2016),('T2019',2018)]:
  axis0,seq,raw=source(year,br)
  prev=None
  for b,days,parent in seq:
   a=tab.loc[br,b].loc[list(NAMES)]
   args=a.qP.to_numpy(),a.vP.to_numpy(),a.start.to_numpy()
   cut=days[-1];axis=[(ds[ds<=cut],y[ds<=cut]) for ds,y in axis0]
   ext=np.r_[days,cut+np.timedelta64(1,'D')]
   z=prior(axis,ext,*args)
   xp=np.log(np.stack([parent[h][:,:,1] for h in H],axis=2))
   np.testing.assert_allclose(xp,np.log(z[0][:-1]),rtol=0.,atol=1.e-9)
   for ix in [0,len(days)-1]:
    pivot=days[ix];clipped=[(ds[ds<pivot],y[ds<pivot]) for ds,y in axis]
    alt=prior(clipped,days[[ix]],*args)
    for x,x0 in zip(alt[:6],z[:6]):np.testing.assert_equal(x,x0[[ix]])
    for x,x0 in zip(alt[6][:5],z[6][:5]):np.testing.assert_equal(x,x0[[ix]])
   flags=np.zeros(len(days),bool);edge=flags.copy()
   counts=np.zeros((len(days),17,3,len(labels)),int);fig=np.zeros((len(days),17,3,10))
   for j,s in enumerate(days):
    if prev is not None:
     edge[j]=j==0
     d,left,za,prevwarm=prev
     assert d<s
     if (z[1][j]==d).all():
      y=[]
      for dates,val in axis:
       k,t=dates.searchsorted([d,s]);assert k+1==t and dates[k]==d
       y.append(val[k])
      y=np.array(y)
      if good(y,z[2][j]&prevwarm,True):
       counts[j],fig[j]=diagnose(left,xp[j],za,view(z,j),y,j>0);flags[j]=True
    prev=(s,xp[j],view(z,j+1),z[2][j+1])
   yield br,b,edge,flags,counts,fig
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
def main():
 detail=[];support=[];history={};gate=[];sums=[]
 for br,b,g,f,c,z in blocks():
  priorG=history.get(br,0)
  for kind,idx in [('I',~g),('G',g)]:
   all_=int(idx.sum());n=int((f&idx).sum())
   active=int(n>=22 if kind=='I' else priorG>=22)
   support.append(dict(branch=br,block=b,kind=kind,all=all_,n=n,priorG=priorG,active=active))
   count=c[idx].sum(0);fig=z[idx].sum(0)
   for j,h in enumerate(H):
    for i,name in enumerate(NAMES):
     detail.append(dict(branch=br,block=b,kind=kind,h=h,ticker=name,all=all_,n=n,**dict(zip(labels,count[i,j])),**dict(zip(fields+['RN'],fig[i,j]))))
  history[br]=priorG+int((f&g).sum())
 for (br,kind),u in pd.DataFrame(support).groupby(['branch','kind']):
  t=u.active.values
  for h in H:
   gate.append(dict(branch=br,h=h,kind=kind,wins=sum(t[:-1]),outer=t[-1],passed=int(t[-1] and 4*sum(t[:-1])>=3*(len(t)-1))))
 for (br,h,kind),u in pd.DataFrame(detail).groupby(['branch','h','kind']):
  for scope,tab in [('total',u),('outer',u[~u.block.str.contains('Q')])]:
   q=tab[['all','n']+labels].sum().to_dict()
   for k in fields:q[k]=np.sqrt(tab[k].sum()/max(1,q['n']))
   q['RN']=tab.RN.sum()
   sums.append(dict(branch=br,h=h,kind=kind,scope=scope,**q))
 for tag,rec in [('support',support),('detail',detail),('summary',sums),('gate',gate)]:output(tag,rec)
 print('PASS')
if __name__=='__main__':main()
