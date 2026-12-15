from core758 import *
from core757 import windows
from run711 import D,P,repo,read,INPUT,subprocess,load,seal,hashlib,pd
card='docs/plany/gibrid/kartochki/K761_krug758.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','81ca84f2d:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}758.csv'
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
def stream():
 seal('SYNTH758.txt')
 assert (D/'TEST758_1.txt').read_text().endswith('OK\n')
 ref=P/'early_757/support.csv'
 assert hashlib.sha256(ref.read_bytes()).hexdigest()=='7cfbf107c1168406f33a8ddb2982976be23fbc185f1188d30073c9193c24c283'
 old=load(ref).set_index(['branch','block','h'])
 INPUT.clear()
 for br,year in [('full',2016),('T2019',2018)]:
  axes,seq,raw=source(year,br)
  cache={}
  for b,s,F in seq:
   cut=np.datetime64(pd.Period(b).start_time,'D')
   for h in H:
    z=windows(axes,s,h);sha=hashlib.sha256(z.tobytes()).hexdigest()
    assert sha==old.at[(br,b,h),'sha256']
    d,x,ok=panel(axes,s,h,z,cache)
    for j in (0,-1):
     prefix=[(ds[ds<s[j]],y[ds<s[j]]) for ds,y in axes]
     win=windows(prefix,s[[j]],h)
     np.testing.assert_equal(win,z[[j]])
     for a1,a2 in zip(panel(prefix,s[[j]],h,win,{}),(d,x,ok)):np.testing.assert_equal(a1,a2[[j]])
    y,v,m=label(raw,s,h)
    yield dict(branch=br,block=b,h=h),axes,s,cut,F[h],sha,hashlib.sha256(d.tobytes()).hexdigest(),ok,x,y,v,m
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
def ready(r):
 return r['days']>=22 and r['names']==17 and r['fdays']>=22 and r['fnames']==17 and min(r['days'+k+str(d)] for k in signals for d in ages)>=22 and min(r['names'+k+str(d)] for k in signals for d in ages)>=9
def run():
 supp=[];gate=[];seen={}
 for meta,axes,s,cut,F,sha,signature,ok,x,y,v,m in stream():
  t,i,a,tt,ii,days,names=seen.setdefault((meta['branch'],meta['h']),([],set(),[],[],set(),{},{}))
  assert not a or max(a)<cut
  p=(y>0).sum(0).min()
  fp=((y>0)&ok).sum(0).min()
  entry=dict(**meta,days=len(set(t)),n=len(t),names=len(i),last=str(max(a)) if a else '',personal=p,active=0,sha256=sha,fdays=len(set(tt)),fn=len(tt),fnames=len(ii),fpersonal=fp,donors=signature)
  for k,c in zip(signals,[0,1,3]):
   for j,d in enumerate(ages):
    key=k+str(d)
    entry['days'+key]=len(days.setdefault(key,set()))
    entry['names'+key]=len(names.setdefault(key,set()))
    if 'Q' in meta['block']:
     u,l=np.where(m&(x[:,:,j,c]!=0))
     days[key].update(s[u]);names[key].update(l)
  entry['active']=int(ready(entry) and min(p,fp)>0)
  supp.append(entry)
  if 'Q' in meta['block']:
   u,j=np.where(m);t.extend(s[u]);i.update(j);a.extend(v[m])
   u,j=np.where(m&ok);tt.extend(s[u]);ii.update(j)
 for (br,h),q in pd.DataFrame(supp).groupby(['branch','h']):
  x=q.active.to_numpy()
  gate.append(dict(branch=br,h=h,wins=x[:-1].sum(),outer=x[-1],passed=int(x[-1] and 4*x[:-1].sum()>=3*(len(x)-1))))
 output('support',supp);output('gate',gate)
 print('PASS' if min(t['passed'] for t in gate) else 'STOP')
if __name__=='__main__':run()
