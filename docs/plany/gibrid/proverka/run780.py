from run777 import D,P,repo,seal,load,pd,subprocess,hashlib,history,digest
from core592 import axis
from core780 import *
card='docs/plany/gibrid/kartochki/K783_krug780.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','bff63158e:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}780.csv'
 t=pd.DataFrame(rec)
 if "block" in t and tag!="clock":
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def stream():
 seal('SYNTH780.txt');seal('FREEZE777.txt')
 assert (D/'TEST780_0.txt').read_text().endswith('OK\n')
 ref=load('files777.csv').set_index('branch')
 old=load('support777.csv');raw2015={}
 for br,raw,days,seq,p,r,w,keys in history():
  assert digest(p)==ref.at[br,'issued'] and digest(r)==ref.at[br,'receipts']
  axes=axis(raw)
  for j,h in enumerate(H):
   xp=p[:,:,j+1]
   bank=receipts(days,axes,xp,h)
   sha=digest(bank)
   mask=days<np.datetime64('2016-01-01')
   if h in raw2015:np.testing.assert_equal(bank[mask],raw2015[h])
   else:raw2015[h]=bank[mask]
   for b,s,F0 in seq:
    key=dict(branch=br,block=b,h=h)
    ix=days.searchsorted(s)
    np.testing.assert_equal(xp[ix],F0[h][:,:,1])
    assert set(old[(old.branch==br)&(old.block==b)].sha256)=={digest(w[ix])}
    for l in [ix[0],ix[-1]]:
     if not l:assert not bank[l].any();continue
     prefix=[(d[d<days[l]],v[d<days[l]]) for d,v in axes]
     np.testing.assert_equal(bank[:l],receipts(days[:l],prefix,xp[:l],h))
    y,v,m=label(raw,s,h)
    u,i=np.where(m);t=days.searchsorted(v[m])
    np.testing.assert_equal(bank[t,i,0],ix[u]+1)
    assert all(e==round(U*Fraction(float(z))/Fraction(float(f)))-U for e,z,f in zip(bank[t,i,1],y[m],xp[ix[u],i]))
    a,near,both=carriers(bank,ix,h)
    assert set(a)==set(t0 for t0 in np.unique(t) if sum((t==t0)&(ix[u]+h==t0))==17)
    info=dict(**key,count=int((y>0).sum()),masked=len(u),mismatch=int((t!=ix[u]+h).sum()),A=len(a),B=len(near),C=len(both),first=str(days[min(both)]) if len(both) else '',last=str(days[max(both)]) if len(both) else '',sha256=sha)
    yield key,info,bank,near,both
def run():
 clocks=[];rows=[];gate=[];past={}
 for key,info,r,b,c in stream():
  br,block,h=key.values()
  clocks.append(info)
  m=[lagtotal(r,c,k*(h+1)) for k in range(4)]
  b1=lagtotal(r,b,h+1)
  for j,k in enumerate('PQD'):
   old=past.setdefault((br,h,k),[0,0,0,0,''])
   n,*M,last=old
   if n:assert last<str(pd.Period(block).start_time.date())
   x,y,z,t=[q[j] for q in m]
   f=check(k,n,M,b1[j],y,len(b),len(c),z)
   rows.append(dict(**key,channel=k,old=n,old0=M[0],old2=M[1],old3=M[2],B=len(b),C=len(c),b1=b1[j],c0=x,c1=y,c2=z,c3=t,shape=f[0],support=f[1],passed=f[2],common=f[3]))
   if 'Q' in block and len(c):past[br,h,k]=[n+len(c),M[0]+x,M[1]+z,M[2]+t,info['last']]
 for (br,h,k),q in pd.DataFrame(rows).groupby(['branch','h','channel']):
  row=dict(branch=br,h=h,channel=k)
  for name in ['support','passed','common']:
   vals=q[name].tolist()
   row[name+'_count']=sum(vals[:-1]);row[name+'_outer']=vals[-1];row[name]=int(vals[-1] and 4*sum(vals[:-1])>=3*(len(vals)-1))
  gate.append(row)
 output('clock',clocks);output('moment',rows);output('gate',gate);print('PASS')
if __name__=='__main__':run()
