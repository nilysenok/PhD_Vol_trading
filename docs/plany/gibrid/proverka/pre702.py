from core702 import *
import pre687 as earlier
from pre696 import D,repo,P,pd,subprocess,read,hashlib,INPUT,frame,parts,axes
from run592 import sha
from run701 import recover,verified
import core618 as old
card='docs/plany/gibrid/kartochki/K705_krug702.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','7e75d8be2:'+card],cwd=D)
def load(path):return pd.read_csv(path,dtype={'block':str},float_precision='round_trip')
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'702.csv'),mode='x',index=False)
def previous(tag):
 f=D/(tag+'701.csv')
 assert hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name in (D/'SHA701.txt').read_text()
 return load(f)
def restore():
 assert 'Ran 14 tests' in (D/'TEST702_0.txt').read_text() and '\nOK\n' in (D/'TEST702_0.txt').read_text()
 saved=frame('freeze').set_index(['branch','block','h','rule']).sha256
 prior=previous('freeze').set_index(['branch','block','h','rule']).sha256
 betas=frame('params').set_index(['branch','block','h'])
 stamps=[]
 for branch,end in [('full',2016),('T2019',2018)]:
  raw=read(end)
  for year in range(2015,end+1):
   for p in parts(year,end):
    edge=np.datetime64(p.start_time,'D')
    stop=np.datetime64(p.end_time,'D')+1
    part=raw[raw.date<=p.end_time]
    days=np.unique(part[part.date>=p.start_time].date.to_numpy(dtype='datetime64[D]'))
    ax=old.axis(part)
    ok,v=target(days,[d for d,_ in ax],stop)
    sync=target(days,axes(raw),stop)
    np.testing.assert_equal(ok,sync[0]);np.testing.assert_equal(v,sync[1])
    pack=old.signals(ax,edge,days)
    X=old.features(ax,days,pack,False)[0]
    U=pack[1];T=np.zeros_like(U)
    for m,h in enumerate(H):
     key=branch,str(p),h
     b=betas.loc[key,[f'b{j}' for j in range(6)]].to_numpy(dtype=float)
     T[:,:,m]=U[:,:,m]*np.exp(np.einsum('tni,i->tn',X[:,:,1:,m],b))
     for code,y in [('T',T[:,:,m]),('XP',U[:,:,m])]:
      sig=sha(y);assert sig==saved.loc[key+(code,)]==prior.loc[key+(code,)]
      stamps.append(sig)
    yield dict(branch=branch,block=str(p)),ax,days,ok,v,U,T
 assert len(stamps)==108
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),frame('source'))
 INPUT.clear()
def main():
 allblocks=list(restore())
 history=recover()
 networks0=previous('networks')
 cf=previous('coeff')
 moments=verified('moments')
 rows=[];edges=[];signals=[];gates=[];params=[]
 for j,(meta,row,sig,ax,v,ok,F,W) in enumerate(earlier.archive()):
  assert sig==history[j]
  key,_,days,good,targets,_,_=allblocks[j]
  assert key==meta
  rows.append(dict(**meta,train=int(ok.sum()),n=int(good.sum()),last=str(days[good][-1]),vmax=str(targets.max())))
  if not ok.any():assert meta['block']=='2015Q1';continue
  assert ok.sum()>=22
  def part(df):return df[(df.branch==meta['branch'])&(df.block==meta['block'])]
  cut=np.datetime64(pd.Period(meta['block']).start_time,'D')
  axes0=[(d[d<cut],y[d<cut]) for d,y in ax]
  r=outcomes(axes0,v[ok],F[ok])
  s=np.unique(np.concatenate([d for d,_ in axes0]))
  t=s[s>=np.datetime64('2015-01-01')][ok]
  g,M=fresh(r,W[ok],t)
  oldm=part(moments);oldm=oldm[oldm.channel=='S']
  assert list(oldm.ticker)==list(NAMES)*3
  eq(oldm.g.to_numpy().reshape(3,17),g)
  eq(oldm[[f'h{i}' for i in range(17)]].values.reshape(3,17,17),M)
  phi,mkt,_=descriptors(axes0,cut)
  R=networks(phi,mkt)['AR']
  ref=part(networks0);ref=ref[ref.rule=='AR'].set_index(['i','j']).w
  eq(R[IJ],ref.reindex([(NAMES[i],NAMES[l]) for i,l in zip(*IJ)]).values)
  Z=normalize(R)
  edges.extend(dict(**meta,i=NAMES[i],j=NAMES[l],w=Z[i,l]) for i,l in zip(*IJ))
  coeff=part(cf)
  for m,h in enumerate(H):
   tag=dict(**meta,h=h)
   base,e,x,u,A=orbit(g[m],M[m],Z)
   center=W[ok,:,m,2].mean(0)
   ae=coeff[(coeff.h==h)&(coeff.rule=='AE')].set_index('ticker').loc[list(NAMES)]
   eq(e,ae.b0.to_numpy()-base)
   eq(center,ae.bx.to_numpy())
   for i,name in enumerate(NAMES):
    params.append(dict(**tag,ticker=name,e=e[i],center=center[i],base=base,**{f'd{k}':x[k,i] for k in range(17)},**{f'm{k}':A[i,k] for k in range(17)}))
   for ch,a in u.items():
    label=dict(**tag,channel=ch)
    gate=barrier(tangents(W[ok,:,m,2]-center,a))
    gates.append(dict(**label,**gate))
    signals.extend(dict(**label,k=k,ticker=name,u=a[k,i]) for k in range(17) for i,name in enumerate(NAMES))
  print(meta,flush=True)
 assert [len(x) for x in [rows,edges,signals,gates,params]]==[18,2176,41616,144,816]
 for name,seq in zip(('coverage','networks','directions','support','params'),(rows,edges,signals,gates,params)):write(name,seq)
 print('PASS',min(x['maximum'] for x in gates),min(x['difference'] for x in gates))
if __name__=='__main__':main()
