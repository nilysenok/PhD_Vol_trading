from core737 import *
from run724 import source,periods,INPUT,load,pd,D,P,repo,subprocess,hashlib,frozen
card='docs/plany/gibrid/kartochki/K740_krug737.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','e13002942:'+card],cwd=D)
def write(tag,entries):
 p=D/f'{tag}737.csv'
 buf=pd.DataFrame(entries).to_csv(index=False).encode()
 if p.exists():assert buf==p.read_bytes()
 else:
  with p.open('xb') as f:f.write(buf)
 print(tag,len(entries),hashlib.sha256(buf).hexdigest())
def export(row):
 return {k:(float(v) if isinstance(v,F) else v) for k,v in row.items()}
def signed(tag,sha):
 p=P/'early_736'/f'{tag}.csv'
 assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
 return load(p)
def run():
 frozen('SYNTH737.txt');frozen('FREEZE735.txt');frozen('FREEZE736.txt')
 assert '\nOK\n' in (D/'TEST737_0.txt').read_text()
 path=P/'early_735/profile.csv'
 assert path.read_bytes()==(D/'profile735.csv').read_bytes() and hashlib.sha256(path.read_bytes()).hexdigest()=='fa6fd0af6a31b68091bc10d6dc8a302ca7761da2abcf69e61ae80b23d9d40b2e'
 a=load(path)
 beta=list(map(int,a[(a.spec=='main')&(a.part=='all')].set_index('ticker').loc[list(NAMES)].b))
 zs=signed('signals','1f8f6e5712fdb24f5831e32cf1618ba9ecf00e6951ee6acbfc51752d95bb4e86')
 prev=signed('summary','77ccecd3f8422f25cb32019755aef1ec6784bbf37029cd3e742c1567e0a5dd50').set_index(['branch','block','h'])
 dec=[];summary=[]
 for br,y in [('full',2016),('T2019',2018)]:
  ax,days,F0=source(y,br)
  A={s:flags(ax,s) for s in days}
  Z={s:code(*t) if t else None for s,t in A.items()}
  ref=zs[zs.branch==br]
  assert list(map(str,days))==list(ref.s)
  assert list(Z.values())==[None if pd.isna(z) else int(z) for z in ref.Z]
  for period in periods(y):
   start=np.datetime64(period.start_time,'D');end=np.datetime64(period.end_time,'D')
   use=np.flatnonzero((days>=start)&(days<=end));s=days[use]
   for cut in (s[0],s[-1]):
    axes=[(ds[ds<cut],rv[ds<cut]) for ds,rv in ax]
    assert flags(axes,cut)==A[cut]
   for k,h in enumerate(H):
    obs=samples(ax,s,F0[use,:,k],[Z[d] for d in s],h)
    data=build(obs,beta,A)
    assert all(max(item[0])<=end for item in data)
    old=prev.loc[br,str(period),h]
    assert len(data)==old.n and sum(len(u[0])>1 for u in data)==old.shifted
    for ch in 'CBI':
     t,r=score(data,ch)
     key=dict(branch=br,block=str(period),h=h,signal=ch)
     summary.append(export(dict(**key,**t)))
     for j,row in enumerate(r):dec.append(export(dict(**key,shift=j,**row)))
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 assert pd.DataFrame(INPUT).to_csv(index=False).encode()==src.read_bytes()
 for tag,v in [('decomp',dec),('summary',summary)]:write(tag,v)
 print(pd.DataFrame(summary).groupby(['branch','h','signal'])[['support','passed']].sum())
 print('PASS')
if __name__=='__main__':run()
