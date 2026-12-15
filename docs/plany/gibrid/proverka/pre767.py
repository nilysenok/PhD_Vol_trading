from run766B import D,P,repo,INPUT,subprocess,load,seal,hashlib,pd,put,verify,raw766
from core767 import *
card='docs/plany/gibrid/kartochki/K770_krug767.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','ee7162c37:'+card],cwd=D)
def output(tag,rec):
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 put(D/f'{tag}767.csv',buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def labels(z,s,h):
 y,v,m,pos,ordn=settle(z,s,h)
 j=np.full_like(y,np.nan)
 for i,ticker in enumerate(NAMES):
  data=z[z.ticker==ticker].set_index('date')
  mask=y[:,i]>0
  j[mask,i]=data.loc[pd.to_datetime(v[mask,i]),'j'].to_numpy()
 np.testing.assert_equal(pos,j>0);np.testing.assert_equal(ordn,j<y)
 return y,v,m,j
def stream():
 unique();seal('SYNTH767.txt');seal('FREEZE766.txt')
 assert (D/'TEST767_0.txt').read_text().endswith('OK\n')
 prev=verify()
 for tag,sha in [('support','fb2e2d63080f3b8be1898c86bb38af19a8abe1154beac1d5527004b4d1ed8aa7'),('gate','eed4e75c5387189f1ded81d069eaea2d6ab26186c98173b223977029fdac4e97')]:
  assert hashlib.sha256((P/f'early_766/{tag}.csv').read_bytes()).hexdigest()==sha
 assert load(D/'gate766.csv').passed.all()
 previous=load(D/'support766.csv').set_index(['branch','block','h','signal']).sort_index()
 counts=load(D/'counts766.csv').set_index(['branch','block','h','signal','side','ticker']).sort_index()
 INPUT.clear()
 for br,year in [('full',2016),('T2019',2018)]:
  old={};records={}
  z,seq,hs=raw766(br,year)
  if year==2016:first=z
  else:pd.testing.assert_frame_equal(first,z[z.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
  axes=[(ds,g.rv.to_numpy(float)) for (ds,_),(_,g) in zip(hs,z.groupby('ticker'))]
  for b,s,F0 in seq:
   cut=np.datetime64(pd.Period(b).start_time,'D')
   x=query(hs,s)
   sha=hashlib.sha256(x.tobytes()).hexdigest()
   assert (previous.loc[(br,b),'sha256']==sha).all() and (prev.loc[(br,b),'sha256']==sha).all()
   for l in [0,-1]:
    early=[(d[d<s[l]],w[d<s[l]]) for d,w in hs]
    np.testing.assert_equal(query(early,s[[l]])[0],x[l])
   for h in H:
    key=dict(branch=br,block=b,h=h)
    fits=[];summ=[]
    for k in 'lsw':
     ref=previous.loc[br,b,h,k]
     parts=old.setdefault((h,k),[])
     rows=records.setdefault((h,k),[])
     d,ct=aggregate(parts,cut)
     assert all(ref['old_'+u]==v for u,v in d.items())
     a=counts.loc[(br,b,h,k,'old'),:].loc[list(NAMES)].to_numpy()
     np.testing.assert_equal(ct,a)
     assert ct[:,0].sum()==len(rows) and sum(r[1] for r in rows)==den*d['days']
     values=prepare(rows,cut)
     ready=bool(valid(d) and values['m']>0 and 0<values['p']<1 and values['sigma']>DQ('1e-6'))
     summ.append(dict(**key,signal=k,days=d['days'],n=len(rows),names=d['names'],zero=d['zero'],positive=d['positive'],ordinary=d['ordinary'],rank=values['rank'],**{nm:float(values[nm]) for nm in ['sigma','c','p','a','m']},ready=int(ready),active=int(ready and ref.active)))
     fits.append((values,rows,ready))
    y,v,m,j=labels(z,s,h)
    yield key,axes,s,F0[h],x,summ,fits,y,v,j
    if 'Q' in b:
     for k in 'lsw':
      use=m&usable(x,k)
      old[h,k].append(extract(s,v,use,j>0,j<y))
      records[h,k].extend(pack(x,k,s,v,m,y,j,F0[h][:,:,1]))
   print('done',br,b,flush=True)
def main():
 gate=[];supp=[]
 for rec in stream():supp+=rec[5]
 for (br,h,k),t in pd.DataFrame(supp).groupby(['branch','h','signal']):
  a=t.active.to_numpy()
  gate.append(dict(branch=br,h=h,signal=k,wins=a[:-1].sum(),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 output('support',supp);output('gate',gate);print('PASS')
if __name__=='__main__':main()
