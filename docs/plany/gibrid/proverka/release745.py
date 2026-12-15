from pre745 import *
from core745 import *
def digest(f):return hashlib.sha256(f.astype('<f8',copy=False).tobytes()).hexdigest()
def generate():
 seal('PREFREEZE745.txt')
 assert (D/'AUDIT745_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate745.csv').passed.all()
 for meta,s,ctx,hist,data in stream():
  h=meta['h']
  if data is None:
   cal,cut=ctx
   if h==1:
    ex=expected(s.astype(int),cut,cal)
    for k in [0,-1]:
     edge=int(s[k].astype(int))
     early=expected(np.array([edge]),cut,[a[a<edge] for a in cal])
     for hh in H:np.testing.assert_equal(early[hh],ex[hh][[k]])
   old=hist[h];t,i,v=old[:3]
   assert (v.astype(int)<cut).all()
   actual0=measure(t,i,v,[d[d<cut] for d in cal])
   pending=[]
   for mode,base in enumerate('RO'):
    row=dict(**meta,base=base)
    fit=model(old,mode,actual0)
    p=fit[0]
    params=[dict(**row,**e) for e in fit[2]]
    assert len(params)==3
    allf=issue(fit,ex[h])
    for j,(rule,(f,d,c)) in enumerate(zip(rules,allf)):
     key=dict(**row,rule=rule)
     theta=params[(j-2)//2]['theta'] if j>=2 else 0.
     rec=dict(**key,**status(old,None),theta=theta,requests=d.size,changed=int(np.count_nonzero(abs(d)>1.e-12)),clipped=c,sha256=digest(f))
     pending.append((key,rec,f,d,p,mode,allf[1][1],params if j==0 else []))
  else:
   for key,rec,f,d,p,mode,c,params in pending:
    yield key,rec,f,d,p,mode,s,data,c,params
def metrics(e,p,f,d,t,v,c):
 row=stats(t,v,e,p,f,d)
 P=.5*(e[:,1]-e[:,0]);delta=d-c
 a=4*delta*(P-c)-2*delta**2
 b=2*delta*(e[:,1]-p)-d*d+c*c
 np.testing.assert_allclose(a,4*d*P-2*d*d-(4*c*P-2*c*c),rtol=0.,atol=1.e-13)
 def flip(y):
  days,j,n=np.unique(t,return_counts=True,return_inverse=True)
  z=y/n[j]/len(days);tot=fsum(z)
  rem=tot-np.bincount(np.unique(v,return_inverse=True)[1],weights=z)
  return int(((np.sign(rem)!=np.sign(tot))&(abs(tot)>1.e-12)&(abs(rem)>1.e-12)).sum())
 return dict(valid=row['n'],days_eval=row['days'],end=row['end'],both=row['pair'],tilt=row['linear'],cost=row['cost'],equal_cost=row['same'],gain_end=row['gend'],gain_both=row['gain'],flip_end=row['flipend'],flip_both=row['flip'],flipC_end=flip(b),flipC_both=flip(a))
def decide(L,G,A):
 records=[]
 supp=load(D/'support745.csv')
 for (br,h),q in L.groupby(['branch','h']):
  for signal in marks:
   within=supp[(supp.branch==br)&(supp.h==h)].set_index('block').active
   flags=[];passed=set(NAMES)
   for blk,x in q.groupby('block',sort=False):
    ok=bool(within[blk])
    for b in 'RO':
     z=x[x.base==b].set_index('rule')
     u=A[(A.branch==br)&(A.block==blk)&(A.h==h)&(A.base==b)&(A.signal==signal)].iloc[0]
     ok&=(u.theta>0 and u.energy>1.e-12)
     for field in ('end','both'):
      ok&=min(z.at[r,field] for r in ['U','C',signal])-z.at[signal+'i',field]>1.e-12
     if 'Q' not in blk:
      a=G[(G.branch==br)&(G.h==h)&(G.axis=='ticker')&(G.base==b)]
      tab=a.pivot(index='key',columns='rule',values=['end','both'])
      assert len(tab)==17
      passed&=set(tab[(tab.end.C-tab.end[signal+'i']>1.e-12)&(tab.both.C-tab.both[signal+'i']>1.e-12)].index)
    flags.append(ok)
   w=sum(flags[:-1])
   records.append(dict(branch=br,h=h,signal=signal,wins=w,outer=int(flags[-1]),names=len(passed),passed=int(flags[-1] and len(passed)>=9 and 4*w>=3*(len(flags)-1))))
 return records
def run():
 L=[];G=[];A=[];sha=hashlib.sha256();size=0
 for key,rec,f,d,p,mode,s,data,c,params in generate():
  A.extend(params)
  t,i,v,x,E=data
  sha.update(f.astype('<f8',copy=False).tobytes());size+=f.nbytes
  j=s.searchsorted(t)
  args=(E[:,mode,-2:],p[i],f[j,i],d[j,i],t,v,c[j,i])
  L.append(dict(**rec,**metrics(*args)))
  if 'Q' not in key['block']:
   for axis,sel in [('month',t.astype('datetime64[M]').astype(str)),('ticker',np.asarray(NAMES)[i])]:
    for k in np.unique(sel):
     m=metrics(*[u[sel==k] for u in args])
     m.pop('flipC_end');m.pop('flipC_both')
     G.append(dict(**key,axis=axis,key=str(k),**m))
 assert len(L)==864 and len(A)==324
 for key,t in [('ledger',L),('params',A),('groups',G),('decision',decide(pd.DataFrame(L),pd.DataFrame(G),pd.DataFrame(A)))]:output(key,t)
 print('PASS',size,sha.hexdigest())
if __name__=='__main__':run()
