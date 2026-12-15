from run720 import *
from core721 import *
card='docs/plany/gibrid/kartochki/K724_krug721.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','11ea53ebe:'+card],cwd=D)
def summarize(ax,blocks,branch):
 panels=[];summaries=[];gates=[];stats=[]
 past=np.empty((0,17,3),bool)
 for block,days,F in blocks:
  hdr=dict(branch=branch,block=block)
  M=centres(ax,days)
  flags,scores=shape(F,M)
  for j in (0,-1):
   cut=days[j];sub=[(t[t<cut],y[t<cut]) for t,y in ax]
   q=days<=cut
   c=centres(sub,days[q]);np.testing.assert_equal(c,M[q])
   v,w=shape(F[q],c)
   np.testing.assert_equal(v,flags[q]);np.testing.assert_equal(w,scores[q])
  frame=pd.DataFrame(dict(**hdr,date=days.astype(str).repeat(17),ticker=np.tile(NAMES,len(days))))
  frame[marks]=flags.reshape(-1,len(marks))
  frame[cols]=scores.reshape(-1,len(cols))
  panels.append(frame)
  for i,ticker in enumerate(NAMES):
   a=frame.iloc[i::17]
   z=a[a.complete>0]
   summary=dict(**hdr,ticker=ticker,requests=len(days),flag_sha=digest(flags[:,i],'i1'),input_sha=sha(F[:,i]),**a[marks].sum().to_dict())
   for key in ['H','R','III']:summary[key]=active(a[key]).sum()
   for key in 'ABC':
    summary[key+'_mean']=a[key].abs().mean();summary[key+'_max']=a[key].abs().max()
   summaries.append(dict(**summary,valid=active(z.III).sum(),opposite=(active(a.B)&active(a.B0)&(a.B*a.B0<0)).sum(),fragile=(active(a.R)&~active(a.C)).sum(),maximum=z.change.max(),average=z.change.mean()))
  live=flags[:,:,-3:].astype(bool)
  for k,key in enumerate('ABC'):
   hist=past[:,:,k];now=live[:,:,k]
   a=hist.any(1).sum();b=hist.sum(0).min();d=now.any(1).sum();e=now.sum(0).min()
   g={nm:(frame[key]*frame[nm]).mean() for nm in gram}
   stats.append(dict(**hdr,signal=key,origins=a,minimum=b,today=d,live=e,active=int(a>=22 and b>=2 and e>=1),share=now.mean(),**g))
  past=np.concatenate((past,live))
 for key in 'ABC':
  good=[r['active'] for r in stats if r['signal']==key]
  n=len(good)-1;w=sum(good[:-1]);o=good[-1]
  gates.append(dict(branch=branch,signal=key,n=n,wins=w,outer=o,passed=int(o and 4*w>=3*n)))
 return {'panel':pd.concat(panels,ignore_index=True),'summary':pd.DataFrame(summaries),'stats':pd.DataFrame(stats),'gate':pd.DataFrame(gates)}
def guard(label):
 for tag in ['FREEZE720.txt','COMMONFREEZE720.txt','SYNTH721.txt']+(['FREEZE721.txt'] if label else []):
  subprocess.run(['shasum','-a','256','-c',tag],cwd=D,check=True)
 assert '\nOK\n' in (D/'TEST721_1.txt').read_text()
def write(blocks,label):
 out=[summarize(*val,k) for k,val in blocks.items()]
 for name in out[0]:
  table=pd.concat([x[name] for x in out],ignore_index=True)
  print(name,len(table))
  if name=='gate':print(table.to_string(index=False))
  if name=='summary':
   old=load(D/f'summary{label}720.csv')
   pd.testing.assert_frame_equal(table[['branch','block','ticker','requests','input_sha']],old[['branch','block','ticker','requests','input_sha']],check_exact=True)
  if name=='panel':
   old=load(D/f'panel{label}720.csv.gz')
   k=['branch','block','date','ticker','ready','ready0','peer']
   pd.testing.assert_frame_equal(table[k],old[k],check_dtype=False,check_exact=True)
   for key in ['III','J','U']:check(old[key],table[key])
  table.to_csv(D/(name+label+'721.csv'+('.gz' if name=='panel' else '')),mode='x',index=False)
if __name__=='__main__':
 guard('')
 blocks,log=pre()
 pd.testing.assert_frame_equal(log,load(D/'archive720.csv'),check_exact=True)
 print('54 SHA XP PASS',flush=True)
 write(blocks,'')
 print('PASS')
