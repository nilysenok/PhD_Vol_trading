from run771 import D,P,repo,INPUT,subprocess,load,seal,hashlib,pd,stream
from core772 import *
card='docs/plany/gibrid/kartochki/K775_krug772.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','9b2086158:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}772.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def export(d):return {k:float(v) if not isinstance(v,int) else v for k,v in d.items()}
def main():
 seal('SYNTH772.txt');seal('FREEZE771.txt')
 assert (D/'TEST772_2.txt').read_text().endswith('OK\n')
 ref=load(D/'moments771.csv').set_index(['branch','block','h','ticker','part'])
 supp=load(D/'support771.csv').set_index(['branch','block','h'])
 eps=mp.mpf('1e-12')
 mom=[];contr=[];support=[];gate=[];past={};mature={}
 for meta,axes,s,x,sha,y,v,m,F in stream():
  br,b,h=meta.values();cut=np.datetime64(pd.Period(b).start_time,'D')
  history=past.setdefault((br,h),[[] for nm in NAMES]);dt=mature.setdefault((br,h),[])
  check(dt,cut)
  active=bool(supp.at[(br,b,h),'strict']);vals=[]
  for i,ticker in enumerate(NAMES):
   tag=dict(**meta,ticker=ticker)
   both=[]
   for part,a in [('old',history[i]),('new',make(s,x,y,F,y>0,i))]:
    z=ref.loc[(br,b,h,ticker,part)]
    assert z.sha256==sha and z.n==len(a)
    out=estimate(a)
    assert abs(float(out[0]['minimum'])-z.minimum)<1e-14
    if part=='old':active&=bool(out[0]['identified'])
    both.append(out)
    mom.append(dict(**tag,part=part,**export(out[0])))
   d=compare(*both);contr.append(dict(**tag,**export(d)));vals.append(d)
   if 'Q' in b:history[i]+=make(s,x,y,F,m,i)
  if 'Q' in b:dt.extend(v[m])
  for k,key in zip('SDL','TDL'):
   pos=names=0
   for d in vals:
    good=d['dot'+key]>eps
    pos+=int(good)
    names+=int(good and (k=='D' or min(d['err0'],d['errC'])-d['err'+key]>eps))
   support.append(dict(**meta,signal=k,active=int(active),positive=pos,names=names,win=int(active and names>=9)))
 for (br,h,k),t in pd.DataFrame(support).groupby(['branch','h','signal']):
  info=dict(branch=br,h=h,signal=k)
  for pre,col in [('','active'),('f','win')]:
   a=t[col].to_numpy()
   info[pre+'wins']=a[:-1].sum()
   info[pre+'outer']=a[-1]
   info[pre+'passed']=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))
  gate.append(info)
 for tag,x in [('moments',mom),('compare',contr),('support',support),('gate',gate)]:output(tag,x)
 print('PASS')
if __name__=='__main__':main()
