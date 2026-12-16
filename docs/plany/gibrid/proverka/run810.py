from release809 import *
from core810 import Ray,joint
from itertools import groupby
def checked():
 seal('SYNTH810.txt')
 assert (D/'TEST810_1.txt').read_text().endswith('OK\n')
 assert hashlib.sha256((D/'SHA809.txt').read_bytes()).hexdigest()=='75eff5d74f8a54ecad1a6ec5e57e20a04a326d5ddf890a636d4dd7ba245c5320'
 seal('FREEZE809.txt')
 ledger=load(D/'ledger809.csv').set_index(['branch','block','h','rule'],verify_integrity=True)
 sha=hashlib.sha256();n=count=0;ext=[]
 for meta,s,f,_,_,_,y,v in generate():
  key=tuple(meta.values())
  mask=y>0
  wt=1/(17*mask.sum(0))
  for j,rule in enumerate(rules):
   a=f[:,:,j];buf=a.astype('<f8',copy=False).tobytes();n+=len(buf);sha.update(buf)
   line=ledger.loc[key+(rule,)]
   assert line.sha256==digest(a) and line.n==mask.sum() and line.days==len(s)
   ratio=np.where(mask,y/a,1.)
   loss=fsum(((ratio-1-np.log(ratio))*wt).flat)
   assert loss==line.loss
   count+=1
  if len(meta['block'])==4:ext.append((meta,s,f,y,v))
 assert n==20330640 and count==len(ledger)==1782 and len(ext)==6
 assert sha.hexdigest()=='942fd429b77b16b8e16c92aa0cfa5fa27ad8b0abe4fa54653f28bc23166fb800'
 print('PASS archive',n,count,sha.hexdigest())
 return ext,ledger
def run():
 ext,ledger=checked()
 days=load(D/'days809.csv')
 R=[];I=[];J=[]
 for br,vals in groupby(ext,key=lambda row:row[0]['branch']):
  vals=list(vals)
  for rule in ['A_J','R_J','S_J']:
   for tag,ref in [('xp','XP'),('own','O_J' if rule=='A_J' else 'A_J')]:
    rr=[];ii=[]
    for meta,s,f,y,v in vals:
     key=dict(**meta,rule=rule,base=tag);t=tuple(meta.values())
     w=1/(17*(y>0).sum(0))
     d,i=np.nonzero(y>0)
     assert np.all(v[d,i]>s[d]) and v[d,i].max()<=s[-1]
     def subset(z):return Ray(f[d[z],i[z],rules.index(ref)],f[d[z],i[z],rules.index(rule)],y[d[z],i[z]],w[i[z]],s[d[z]],v[d[z],i[z]])
     ray=subset(slice(None));rr.append(ray)
     rec=ray.result()
     tbl=days[(days.branch==br)&(days.rule==rule)&(days.h==meta['h'])]
     np.testing.assert_equal(tbl.date.to_numpy(),s.astype(str))
     np.testing.assert_allclose(np.bincount(d,weights=ray.value(1.),minlength=len(s)),tbl[tag],rtol=0,atol=1e-14)
     assert abs(rec['gain']-fsum(tbl[tag]))<1e-14
     assert abs(rec['gain']-(ledger.at[t+(ref,),'loss']-ledger.at[t+(rule,),'loss']))<1e-14
     R.append(dict(**key,**rec))
     for j,nm in enumerate(NAMES):
      personal=subset(i==j);ii.append(personal)
      I.append(dict(**key,ticker=nm,**personal.personal()))
     assert fsum(a.dv for a in ii[-17:])<=ray.dv+1.e-14
    for family in 'HVI':
     J.append(dict(branch=br,block=meta['block'],rule=rule,base=tag,family=family,**joint(ii if family=='I' else rr,family)))
 assert (len(R),len(I),len(J))==(36,612,36)
 for tag,rec in [('ray',R),('personal',I),('joint',J)]:
  path=D/f'{tag}810.csv';buf=pd.DataFrame(rec).to_csv(index=False).encode()
  if path.exists():assert path.read_bytes()==buf
  else:path.write_bytes(buf)
  print(tag,len(rec),hashlib.sha256(buf).hexdigest())
 print('PASS')
if __name__=='__main__':run()
