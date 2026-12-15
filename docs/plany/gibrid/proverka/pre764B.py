from core764B import *
from run711 import D,P,repo,read,INPUT,subprocess,load,seal,hashlib,pd
card='docs/plany/gibrid/kartochki/K767_krug764.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','e2deb365d:'+card],cwd=D)
cardB='docs/plany/gibrid/kartochki/K767B_krug764.md'
assert (repo/cardB).read_bytes()==subprocess.check_output(['git','show','27a562696:'+cardB],cwd=D)
def output(tag,rec):
 f=D/f'{tag}764B.csv'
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
import gzip
def sha(a):return hashlib.sha256(a.tobytes()).hexdigest()
def history(num,year,axes,records):
 count=21 if num==762 else 16
 buf=gzip.decompress((D/f'daily{num}_{year}.gz').read_bytes())
 assert hashlib.sha256(buf).hexdigest()==records.sha256
 data=np.frombuffer(buf,dtype='<i8').reshape(-1,count)
 assert len(data)==records.rows==sum(len(d) for d,y in axes)
 return list(zip([d for d,y in axes],np.split(data,np.cumsum([len(d) for d,y in axes])[:-1])))
def stream():
 unique()
 seal('ORIGINAL764.txt')
 seal('PREFREEZE764.txt')
 seal('SYNTH764B.txt')
 assert (D/'TEST764B_0.txt').read_text().endswith('OK\n')
 refs={}
 for num,a,b in [(762,'1d26d783cec9590eea7a2adee80f2ae12534a07424095db84edbf26d5112f489','3cc358a6a6a736997a617ce7022f63ffb5342561cae7f986f80739707fe861fe'),(763,'185572a3784d2ae2e3405b3de357b4f9a6baf63c0d0042109e22cca219bba3f4','cb15ae32681fd5a8c4ccc208f16e7092550f31d85f3cd5518db718f518d36dcc')]:
  seal(f'FREEZE{num}.txt')
  for tag,w in [('files',a),('support',b)]:
   path=P/f'early_{num}/{tag}.csv'
   assert hashlib.sha256(path.read_bytes()).hexdigest()==w
   refs[num,tag]=load(path)
 ok=load(D/'gate763.csv')
 assert len(ok)==18 and ok.passed.all()
 INPUT.clear()
 for br,year in [('full',2016),('T2019',2018)]:
  axes,seq,raw=source(year,br)
  hs=[history(n,year,axes,refs[n,'files'].set_index('branch').loc[br]) for n in (762,763)]
  for b,s,F0 in seq:
   cut=np.datetime64(pd.Period(b).start_time,'D')
   assert all((d[d.searchsorted(s)-1]<s).all() for d,_ in axes)
   a,u,x=readout(*hs,s)
   for j in [0,-1]:
    early=[[(d[d<s[j]],w[d<s[j]]) for d,w in hist] for hist in hs]
    for v,z in zip(readout(*early,s[[j]]),(a,u,x)):np.testing.assert_equal(v[0],z[j])
   for num,data in [(762,a),(763,u)]:
    rows=refs[num,'support']
    part=rows[(rows.branch==br)&(rows.block==b)]
    assert len(part)==(9 if num==762 else 18) and set(part.sha256)=={sha(data)}
   y,v,m=[np.stack(items,2) for items in zip(*(label(raw,s,h) for h in H))]
   assert (v[m]<=s[-1]).all() and (s[np.where(m)[0]]<v[m]).all()
   yield dict(branch=br,block=b),axes,s,cut,np.stack([F0[h] for h in H],2),sha(a),sha(u),part.set_index(['h','signal']),x,y,v,m
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
def count(mem,s,v,mask,x):
 days,names,dt,acts,counts=mem
 rec=(len(days),len(dt),len(names),str(max(dt)) if dt else '')
 older=[(len(k),int((num>0).sum()),int(num.min())) for k,num in zip(acts,counts)]
 a,i=np.where(mask);days.update(s[a]);names.update(i);dt.extend(v[mask])
 for j in range(6):
  sel=mask&(x[:,:,j]!=0)
  counts[j]+=sel.sum(0);acts[j].update(s[sel.any(1)])
 return rec,older
def run():
 supp=[];gate=[];seen={}
 for meta,axes,s,cut,F0,sha1,sha2,old,x,y,v,m in stream():
  br,b=meta.values();current=[];hot=True
  for j,h in enumerate(H):
   st=[]
   for mode,mask in [('regular',m),('match',shared(m))]:
    hist=seen.setdefault((br,h,mode),(set(),set(),[],[set() for _ in signals],np.zeros((6,17),int)))
    validate(cut,hist[2])
    st.append(count(hist,s,v[:,:,j],mask[:,:,j],x))
   (base,prev),(common,contrast)=st
   hot &= common[0]>=22 and common[2]==17
   for k,signal in enumerate(signals):
    z=old.loc[(h,signal)]
    assert (z.days,z.n,z.names,z['last'] if z.n else '')==base
    assert (z.old_days,z.old_names,z.old_min)==prev[k]
    present=y[:,:,j]>0
    non=present&(x[:,:,k]!=0)
    assert (non.any(1).sum(),non.any(0).sum(),non.sum(0).min())==(z.new_days,z.new_names,z.new_min)
    assert z.strict==int(base[0]>=22 and base[2]==17 and prev[k][0]>=22 and prev[k][2]>0 and z.new_min>0 and z.personal>0)
    days,names,minimum=contrast[k]
    hot &= days>=22 and minimum>=1
    current.append(dict(**meta,h=h,signal=signal,**dict(zip('days n names last mdays mn mnames mlast'.split(),base+common)),old_days=days,old_names=names,old_min=minimum))
  for rec in current:supp.append(dict(**rec,train=int(hot),active=int(hot and old.strict.all()),first=sha1,second=sha2))
 for (br,h),q in pd.DataFrame(supp).groupby(['branch','h']):
  x=q[q.signal=='x'].active.to_numpy()
  gate.append(dict(branch=br,h=h,wins=x[:-1].sum(),outer=x[-1],passed=int(x[-1] and 4*x[:-1].sum()>=3*(len(x)-1))))
 output('support',supp);output('gate',gate)
 for tag in ('support','gate'):
  assert (D/f'{tag}764.csv').read_bytes()==(D/f'{tag}764B.csv').read_bytes()
 print('PASS' if min(t['passed'] for t in gate) else 'STOP')
if __name__=='__main__':run()
