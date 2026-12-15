from core759 import *
from run711 import D,P,repo,read,INPUT,subprocess,load,seal,hashlib,pd
card='docs/plany/gibrid/kartochki/K762_krug759.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','b06083c44:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}759.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert buf==f.read_bytes()
 else:
  with f.open('xb') as a:a.write(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
from pre728 import source
def digest(a):return hashlib.sha256(a.astype('<f8',copy=False).tobytes()).hexdigest()
def current(mem,s,v,train,y,mask):
 days,names,last=mem
 active=(y>0)&mask
 counts=(len(days),len(names),active.sum(0).min())
 j,i=np.where(train&mask)
 days.update(s[j]);names.update(i);last.extend(v[j,i])
 return counts
def run():
 seal('SYNTH759.txt')
 assert (D/'TEST759_0.txt').read_text().endswith('OK\n')
 ref=D/'support746.csv'
 assert hashlib.sha256(ref.read_bytes()).hexdigest()=='eda644d671cd29c809ce7ade9ece9e2750c4145f7facbe9587b507aff73c0ea6'
 old=load(ref).set_index(['branch','block','h'])
 INPUT.clear()
 support=[];geo=[];means=[];gate=[]
 for br,year in [('full',2016),('T2019',2018)]:
  axes,seq,raw=source(year,br)
  seen={}
  for b,s,F0 in seq:
   cut=np.datetime64(pd.Period(b).start_time,'D')
   a=rawdata(axes,s)
   for j in [0,-1]:
    early=[(d[d<s[j]],y[d<s[j]]) for d,y in axes]
    np.testing.assert_equal(rawdata(early,s[[j]]),a[[j]])
   valid=(a[:,:,:,0]>0).sum(2)
   full=valid==44;ok=valid>0
   for h in H:
    meta=dict(branch=br,block=b,h=h)
    y,v,m=label(raw,s,h)
    assert (v[m]<=s[-1]).all() and (v[m]>np.broadcast_to(s[:,None],v.shape)[m]).all()
    mem=seen.setdefault(h,[(set(),set(),[]) for _ in range(3)])
    assert all(not x[2] or max(x[2])<cut for x in mem)
    z=old.loc[(br,b,h)]
    assert len(mem[0][2])==z.n and (not z.n or str(max(mem[0][2]))==z['last'])
    assert current(mem[0],s,v,m,y,True)==(z.days,z.names,z.personal)
    d,l,p=current(mem[1],s,v,m,y,ok);fd,fl,fp=current(mem[2],s,v,m,y,full)
    X=panel(a,h)
    stats=geometry(X[ok])
    for k,r,w,u in stats:geo.append(dict(**meta,signal=k,rank=r,without=w,rms=u))
    test=all(r==w+1 and u>1e-6 for _,r,w,u in stats)
    o,i,n,_,vv=X[:,:,2:7].transpose(2,0,1)
    prod=np.sign(o)*np.sign(i)
    sha=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
    assert (vv>=n).all() and (X[~ok]==0).all()
    support.append(dict(**meta,raw=sha(a),sha256=sha(X),n=ok.size,full=full.sum(),partial=(ok&~full).sum(),missing=(~ok).sum(),same=(prod>0).sum(),opposite=(prod<0).sum(),greater=(vv>n).sum(),less=(vv<n).sum(),days=d,names=l,personal=p,fdays=fd,fnames=fl,fpersonal=fp,ready=int(test and d>=22 and l==17 and p>0),strict=int(test and fd>=22 and fl==17 and fp>0)))
    means.append(dict(**meta,**dict(zip(fields,[sum(map(int,col.flat))/(P10*ok.size) for col in X.transpose(2,0,1)]))))
   print(br,b,flush=True)
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
 for (br,h),q in pd.DataFrame(support).groupby(['branch','h']):
  info=dict(branch=br,h=h)
  for pre,col in [('','ready'),('f','strict')]:
   a=q[col].to_numpy()
   info[pre+'wins']=a[:-1].sum()
   info[pre+'outer']=a[-1]
   info[pre+'passed']=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))
  gate.append(info)
 for tag,x in [('support',support),('geometry',geo),('means',means),('gate',gate)]:output(tag,x)
 print('PASS')
if __name__=='__main__':run()
