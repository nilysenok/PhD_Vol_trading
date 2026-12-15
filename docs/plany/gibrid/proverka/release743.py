from pre743b import *
def digest(f):return hashlib.sha256(f.astype('<f8',copy=False).tobytes()).hexdigest()
def generate():
 seal('PREFREEZE743.txt')
 assert (D/'AUDIT743_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate743.csv').passed.all()
 for meta,s,x,hist,data in stream():
  h=meta['h']
  if data is None:
   pending=[]
   for mode,base in enumerate('RO'):
    p=centre(hist[h],mode)
    for rule in rules:
     if rule=='U':
      train=hist[h];j=None;theta=0.;X=x[:,:,0]
     else:
      j='FDW'.index(rule[0])
      train=hist[22 if rule[1]=='T' else h]
      theta=slope(train,mode,j,rule[1]);X=x[:,:,j]
     f,d,c=predict(p,X,theta)
     key=dict(**meta,base=base,rule=rule)
     rec=dict(**key,**status(train,j),theta=theta,requests=d.size,changed=int(np.count_nonzero(d)),clipped=c,sha256=digest(f))
     pending.append((key,rec,f,d,p,mode))
  else:
   for key,rec,f,d,p,mode in pending:
    yield key,rec,f,d,p,mode,s,data
def metrics(e,p,f,d,t,v):
 row=stats(t,v,e,p,f,d)
 return dict(valid=row['n'],days_eval=row['days'],end=row['end'],both=row['pair'],tilt=row['linear'],cost=row['cost'],equal_cost=row['same'],gain_end=row['gend'],gain_both=row['gain'],flip_end=row['flipend'],flip_both=row['flip'])
def decide(L,G):
 records=[]
 supp=load(D/'support743.csv')
 for (br,h),q in L.groupby(['branch','h']):
  for signal in 'FDW':
   within=supp[(supp.branch==br)&(supp.h==h)&(supp.signal==signal)].groupby('block').active.min()
   flags=[];passed=set(NAMES)
   for blk,x in q.groupby('block',sort=False):
    ok=bool(within[blk])
    for b in 'RO':
     z=x[x.base==b].set_index('rule')
     ok&=z.at[signal+'T','theta']>0
     for field in ('end','both'):
      ok&=z.at[signal+'T',field]+1.e-12<min(z.at[r,field] for r in ['U',signal+'J'])
     if 'Q' not in blk:
      a=G[(G.branch==br)&(G.h==h)&(G.axis=='ticker')&(G.rule==signal+'T')&(G.base==b)]
      assert len(a)==17
      passed&=set(a.loc[(a.gain_end>1.e-12)&(a.gain_both>1.e-12),'key'])
    flags.append(ok)
   w=sum(flags[:-1])
   records.append(dict(branch=br,h=h,signal=signal,wins=w,outer=int(flags[-1]),names=len(passed),passed=int(flags[-1] and len(passed)>=9 and 4*w>=3*(len(flags)-1))))
 return records
def run():
 L=[];G=[];sha=hashlib.sha256();size=0
 for key,rec,f,d,p,mode,s,data in generate():
  t,i,v,x,E=data
  sha.update(f.astype('<f8',copy=False).tobytes());size+=f.nbytes
  j=s.searchsorted(t)
  args=(E[:,mode,-2:],p[i],f[j,i],d[j,i],t,v)
  L.append(dict(**rec,**metrics(*args)))
  if 'Q' not in key['block']:
   for axis,sel in [('month',t.astype('datetime64[M]').astype(str)),('ticker',np.asarray(NAMES)[i])]:
    for k in np.unique(sel):
     G.append(dict(**key,axis=axis,key=str(k),**metrics(*[u[sel==k] for u in args])))
 assert len(L)==756
 for key,t in [('ledger',L),('groups',G),('decision',decide(pd.DataFrame(L),pd.DataFrame(G)))]:output(key,t)
 print('PASS',size,sha.hexdigest())
if __name__=='__main__':run()
