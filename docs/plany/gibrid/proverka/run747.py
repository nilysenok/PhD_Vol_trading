from core747 import *
from run711 import D,P,repo,read,INPUT,subprocess,load,seal,hashlib,pd
card='docs/plany/gibrid/kartochki/K750_krug747.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','8fc166601:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}747.csv'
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
def tabulate(bank,meta,cut):
 pm=[];nm=[];targets=np.array([len(set(v)) for v in bank.v]);same=np.array(list(map(len,bank.v)))
 valid=(same>=22)&(targets>=22)
 for a,(i,j) in enumerate(zip(I,J)):
  last=max(bank.v[a]) if same[a] else None
  assert last is None or last<cut
  pm.append(dict(**meta,i=NAMES[i],j=NAMES[j],both=bank.both[a],same=same[a],dates=targets[a],last=str(last) if last is not None else ''))
 for i,ticker in enumerate(NAMES):
  sel=(I==i)|(J==i)
  nm.append(dict(**meta,ticker=ticker,partners=valid[sel].sum(),minimum=same[sel].min(),maximum=same[sel].max()))
 total=bank.both.sum();shared=same.sum()
 c=dict(days=bank.days,full=bank.full,both=total,same=shared,lost=total-shared,minimum=same.min(),minimum_v=targets.min())
 return pm,nm,c
def run():
 seal('SYNTH747.txt')
 assert '\nOK\n' in (D/'TEST747_0.txt').read_text()
 pairs=[];names0=[];geom=[];decision=[]
 INPUT.clear()
 for br,year in [('full',2016),('T2019',2018)]:
  _,seq,raw=source(year,br)
  histories={h:Bank() for h in H}
  for b,s,F in seq:
   cut=np.datetime64(pd.Period(b).start_time,'D')
   for h in H:
    bank=histories[h]
    meta=dict(branch=br,block=b,h=h)
    pm,nm,c=tabulate(bank,meta,cut)
    pairs+=pm;names0+=nm
    B=F[h][:,:,0];XP=F[h][:,:,1]
    assert (B>0).all() and (XP>0).all()
    x=(XP-B)/(XP+B)
    for k,(sig,q) in enumerate(zip('MVH',current(x))):
     info=ranks(bank.G[k])
     weak=c['days']>=22 and min(t['partners'] for t in nm)>0 and info['proj34']==info['rank18']+16
     strong=weak and min(c['minimum'],c['minimum_v'])>=44 and info['proj50']==info['rank34']+16
     geom.append(dict(**meta,signal=sig,**c,**info,**q,weak=int(weak),strong=int(strong)))
    if 'Q' in b:
     _,v,train=label(raw,s,h)
     for a,w,t in zip(x,v,train):
      z0,z,_=exclusion(a)
      bank.gather(t,w,a,z0,[project(col) for col in z.T])
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
 for (br,h,sig),q in pd.DataFrame(geom).groupby(['branch','h','signal']):
  for mode in ('weak','strong'):
   n=q[mode].iloc[:-1].sum()
   o=q[mode].iloc[-1]
   decision.append(dict(branch=br,h=h,signal=sig,mode=mode,wins=n,outer=o,passed=int(o and n*4>=3*(len(q)-1))))
 for tag,r in [('pairs',pairs),('names',names0),('geometry',geom),('decision',decision)]:output(tag,r)
 print('PASS')
if __name__=='__main__':run()
