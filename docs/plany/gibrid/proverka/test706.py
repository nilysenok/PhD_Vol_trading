from core705 import *
import core706 as new
from test704 import Extra,Test,unittest,pd
class Checks(unittest.TestCase):
 def test_opponents(self):
  for key,word in new.FAM.items():
   t={s:np.ones(13) for s in new.RULES};t[word]*=0
   assert new.verdict(key,t,9)['passed']
   for code in new.AGAINST[key]:
    t[code][-1]=0.
    assert not new.verdict(key,t,17)['passed']
    t[code][-1]=1.
 def test_algebra(self):
  rng=np.random.default_rng(42)
  for case in range(2):
   personal=np.full(17,.85) if case==0 else rng.uniform(.25,1.75,17)
   ready=np.arange(17)!=0
   common=personal[ready].mean()
   prep=[dict(ticker=name,ready=ready[i],personal=personal[i] if ready[i] else 1.,common=common) for i,name in enumerate(NAMES)]
   mat=np.exp(rng.normal(size=(90,17,27)))
   flags=rng.integers(0,2,(90,17,8))
   good=flags[:,:,0].astype(bool)&ready
   x=mat[:,:,1]
   mat[:,:,5]=x*np.where(good,personal,1.)
   for j in range(6,27):mat[:,:,j]=np.where(good,mat[:,:,j],x)
   out,div=new.transform(mat,flags,prep)
   y=np.exp(rng.normal(size=x.shape))
   items=new.interact(y,out,div)
   assert len(items)==6 and all(item['cross']!=0 for item in items)
   for i,code in enumerate(new.RULES[27:],27):
    np.testing.assert_equal(out[:,:,i][~good],x[~good])
    if not case and code.startswith('G'):
     eq(out[:,:,i],out[:,:,new.RULES.index('N'+code[1:])])
   p=(div['N']-1)*(y/x-y/mat[:,:,6])
   assert (p>0).any() and (p<0).any()

 def test_shape(self):
  y=np.array([0.,1.,4.,8.,12.,1.e7])
  z=atoms(y,np.ones_like(y),np.ones_like(y))
  eq(z[2],[1,2,1,4]);eq(z[4,2]/12,9/16)
  assert z[:,0].argmax()==2 and np.all(np.diff(z[:,1])>0) and z[-1,1]<8
  assert (z[0]==0).all()
 def test_decision(self):
  for ch,r in FAM.items():
   for n in (4,12):
    a={code:np.ones(n+1) for code in RULES}
    a[r]*=0
    assert verdict(ch,a,9)['passed'] and not verdict(ch,a,8)['passed']
    for ctrl in AGAINST[ch]:
     a[ctrl][-1]=1.e-10
     assert not verdict(ch,a,17)['passed']
     a[ctrl][-1]=1.
    a['XP'][:n//4+1]=0
    assert not verdict(ch,a,17)['passed']
 def test_one_class(self):
  f=np.ones((23,8),np.uint8)
  for y in (1.,12.):
   z=atoms(np.full(23,y),np.ones(23),np.ones(23))
   a=Sample(np.arange(23),f,z)
   bank=estimate(a,a)
   eq(bank['J',7][2],bank['J',1][2])
   assert bank['J',7][0]==0
   assert not adequate(a,Sample(a.v,f,z*0))[2]
 def test_paths(self):
  rows=[]
  for branch,end in [('full',2016),('T2019',2018)]:
   d0=np.arange('2014-01-01',f'{end+1}-01-01',dtype='datetime64[D]')
   ax=[];rng=np.random.default_rng(42)
   for i in range(17):
    d=np.delete(d0,480) if not i else d0
    y=np.exp(rng.standard_normal(len(d)));y[::37]=0.
    if NAMES[i]=='IRAO':y[d==BAD]=np.nan
    ax.append((d,y))
   days=d0[d0>=np.datetime64('2015-01-01')]
   xp=rng.uniform(.25,2.,(len(days),17,3))
   snap=observe(ax,days,xp)
   for p in [*pd.period_range('2015Q1',f'{end-1}Q4',freq='Q'),pd.Period(end,freq='Y')]:
    cut=np.datetime64(p.start_time,'D')
    stop=np.datetime64(p.end_time,'D')
    t=sample(days,ax,cut,snap,xp);past=training(days,ax,cut,snap,xp)
    for k,obj in t.items():
     np.testing.assert_equal(obj.v,past[k].v);eq(obj.z[:,3],past[k].z[:,4])
    here=(days>=cut)&(days<=stop)
    cv,cells,ms,f=block(dict(branch=branch,block=str(p)),t,snap[2][here],xp[here])
    rows.extend(cv)
    norms,err=new.normalize(cv,cells)
    assert err<1.e-11
    for m,h in enumerate(H):
     early=np.stack([f[h,i] for i in range(17)],axis=1)
     original=np.concatenate([np.repeat(xp[here,:,m,None],5,axis=-1),early],axis=-1)
     inputs=snap[2][here,:,m]
     settings=[r for r in norms if r['h']==h]
     out,div=new.transform(original,inputs,settings)
     assert out.shape==(*original.shape[:2],53)
     new.interact(rng.uniform(.1,2.,out.shape[:2]),out,div)
     for pos in (0,-1):
      j=np.flatnonzero(here)[pos]
      clip=[(d[d<days[j]],y[d<days[j]]) for d,y in ax]
      this=observe(clip,[days[j]],xp[[j]])[2][:,:,m]
      again,_=new.transform(original[[pos]],this,settings)
      np.testing.assert_equal(again,out[[pos]])
    for j in np.flatnonzero(here)[[0,-1]]:
     for z in [[(d[d<days[j]],y[d<days[j]]) for d,y in ax],[(d,np.where(d>=days[j],999.,y)) for d,y in ax]]:
      for ref,x in zip(snap,observe(z,[days[j]],xp[j:j+1])):np.testing.assert_equal(ref[j],x[0])
    for (h,i),val in f.items():
     assert val.shape==(here.sum(),22)
     if p==pd.Period('2015Q1'):np.testing.assert_equal(val,np.tile(xp[here,i,H.index(h),None],(1,22)))
     else:
      ff=snap[2][here,i,H.index(h)]
      for j in np.flatnonzero(ff[:,0])[:1]:
       state=dict(zip(COLS,code(ff[j:j+1,1:])[0]));state['0']=0
       for k,rule in enumerate(R):
        vals=[next(x['m'+str(l)] for x in cells if x['h']==h and x['ticker']==NAMES[i] and x['flag']==ch and x['state']==state[ch]) for l,ch in enumerate(rule)]
        eq(fsum(vals)*xp[here,i,H.index(h)][j],val[j,k])
  assert all(r['passed'] for r in gate(rows))
if __name__=='__main__':unittest.main()
