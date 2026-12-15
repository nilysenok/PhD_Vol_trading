from core777 import *
from run711 import D,P,repo,INPUT,subprocess,load,seal,hashlib,pd
from pre728 import source
card='docs/plany/gibrid/kartochki/K780_krug777.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','d0304fdab:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}777.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def digest(x):return hashlib.sha256(x.tobytes(order='C')).hexdigest()
def history():
 seal('SYNTH777.txt');assert (D/'TEST777_1.txt').read_text().endswith('OK\n')
 INPUT.clear()
 for br,year in [('full',2016),('T2019',2018)]:
  axes,seq,raw=source(year,br)
  days=np.concatenate([s for b,s,f in seq])
  assert np.all(days[1:]>days[:-1])
  arrays=[]
  for b,s,F0 in seq:
   for h in H:np.testing.assert_equal(F0[h][:,:,0],F0[1][:,:,0])
   arrays.append(np.stack([F0[1][:,:,0],*[F0[h][:,:,1] for h in H]],axis=-1))
  p=np.concatenate(arrays).astype('<f8',order='C')
  rec,w,keys=panel(axes,days,p)
  for b,s,_ in seq:
   for l in days.searchsorted(s[[0,-1]]):
    for i,(ds,y) in enumerate(axes):
     t=(ds>=days[0])&(ds<days[l])
     r2,x2,_=personal(ds[t],y[t],days[:l+1],p[:l,i])
     np.testing.assert_equal(r2[:l],rec[:l,i]);np.testing.assert_equal(x2[-1],w[l,i])
  if year==2016:
   early=(days,p,rec,w,raw)
  else:
   d,p0,r0,w0,a0=early
   pd.testing.assert_frame_equal(a0,raw[raw.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
   t=d.searchsorted(np.datetime64('2016-01-01'))
   np.testing.assert_equal(days[:len(d)],d)
   for x,y in [(p,p0),(rec,r0),(w,w0)]:np.testing.assert_equal(x[:t],y[:t])
   np.testing.assert_equal(rec[:len(d),:,[0,1,5]],r0[:,:,[0,1,5]])
   np.testing.assert_equal(w[:len(d),:,:14],w0[:,:,:14])
  yield br,raw,days,seq,p,rec,w,keys
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
def main():
 files=[];clocks=[];supp=[];gate=[]
 prev=load(D/'support746.csv').set_index(['branch','block','h'])
 for br,a,days,seq,p,rec,w,keys in history():
  files.append(dict(branch=br,days=len(days),issued=digest(p),receipts=digest(rec)))
  old={h:[set(),set(),[],{k:(set(),np.zeros(17,int)) for k in 'fsl'}] for h in H}
  for b,s,_ in seq:
   tag=dict(branch=br,block=b)
   x=w[days.searchsorted(s)]
   sha=digest(x)
   for nm,z,k0 in zip(NAMES,x.transpose(1,0,2),keys):
    row=dict(**tag,ticker=nm,days=len(s),**{f'v{j}':int(v) for j,v in enumerate(z.sum(0))},both=int(((z[:,6]==21)&(z[:,10]==21)).sum()),fresh=int((z[:,9]>0).sum()))
    for h,t in zip(H,k0):
     dates=t[t<s[-1]]
     row['first'+str(h)]=str(dates[0]) if len(dates) else ''
     row['last'+str(h)]=str(dates[-1]) if len(dates) else ''
    clocks.append(row)
   for h in H:
    ds,idx,vv,active=old[h]
    y,v,m=label(a,s,h)
    ref=prev.loc[br,b,h]
    assert (len(ds),len(idx),len(vv))==(ref.days,ref.names,ref.n)
    if vv:assert max(vv)<s[0] and str(max(vv))==ref['last']
    for j,k in enumerate('fsl'):
     q,u=active[k];ok=(x[:,:,6]>0)&(x[:,:,10]>0)&(x[:,:,14+j]==1)
     now=ok&(y>0)
     status=len(q)>=22 and u.min()>0 and now.sum(0).min()>0
     supp.append(dict(**tag,h=h,signal=k,days=len(ds),n=len(vv),names=len(idx),last=str(max(vv)) if vv else '',old_days=len(q),old_names=(u>0).sum(),old_min=u.min(),new_days=now.any(1).sum(),new_names=now.any(0).sum(),new_min=now.sum(0).min(),active=int(status),sha256=sha))
     if 'Q' in b:
      q.update(s[(m&ok).any(1)]);u+=(m&ok).sum(0)
    if 'Q' in b:
     j,i=np.where(m);ds.update(s[j]);idx.update(i);vv.extend(v[m])
  print('done',br,flush=True)
 for (br,h,k),t in pd.DataFrame(supp).groupby(['branch','h','signal']):
  a=t.active.to_numpy()
  gate.append(dict(branch=br,h=h,signal=k,wins=a[:-1].sum(),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 for tag,r in [('files',files),('clock',clocks),('support',supp),('gate',gate)]:output(tag,r)
 print('PASS')
if __name__=='__main__':main()
