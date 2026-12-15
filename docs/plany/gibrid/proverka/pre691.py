from core691 import *
from pre687 import archive,pd,D,INPUT,subprocess
def own(tag):return pd.read_csv(D/(tag+'687.csv'),dtype=str,keep_default_na=False)
def restore():
 assert 'Ran 4 tests' in (D/'TEST691_0.txt').read_text() and 'OK' in (D/'TEST691_0.txt').read_text()
 stamps=own('signatures').to_dict('records')
 prior={};stable={}
 for j,(key,row,stamp,axes,v,ok,F,_) in enumerate(archive()):
  assert stamp==stamps[j]
  edge=np.datetime64(pd.Period(key['block']).start_time,'D')
  cal=[z for z,_ in axes]
  day=np.unique(np.concatenate(cal))
  day=day[day>=np.datetime64('2015-01-01')]
  u=day[day<edge]
  a=invert(day,cal,edge,F)
  b=invert(u,[z[z<edge] for z in cal],edge,F.copy(order='C'))
  assert a[0]==b[0]
  for x,y in zip(a[1:],b[1:]):np.testing.assert_equal(x,y)
  info,t,idx,f,Q=a
  assert digest(u.astype('<f8'))==stamp['s']
  np.testing.assert_equal(Q>=0,~np.isnat(v))
  np.testing.assert_equal(u[Q[Q>=0]],v[Q>=0])
  np.testing.assert_equal((Q>=0).all((1,2)),ok)
  if info['complete']:
   assert np.all(t<edge)
   for i,z in enumerate(cal):
    for k,h in enumerate(H):
     np.testing.assert_equal(z[z.searchsorted(t)-h],u[idx[:,i,k]])
  branch=key['branch']
  if branch in prior:
   for old,x in zip(prior[branch],(t,idx,f)):np.testing.assert_equal(x[:len(old)],old)
  prior[branch]=(t,idx,f)
  hashes=dict(**key,targets=digest(t),xp=digest(f),sha=info['sha'],input=stamp['xp'])
  if 'Q' in key['block']:
   for tag in ('targets','xp','sha','input'):assert stable.setdefault((key['block'],tag),hashes[tag])==hashes[tag]
  yield dict(**key,**info),hashes,axes,t,f,idx,u
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT).astype(str),own('source'))
def write(tag,items):
 pd.DataFrame(items).to_csv(D/(tag+'691.csv'),index=False,mode='x')
if __name__=='__main__':
 rows=[];stamps=[]
 for row,stamp,*_ in restore():
  rows.append(row);stamps.append(stamp)
  print(row,flush=True)
 write('support',rows);write('stamps',stamps);write('source',INPUT)
 for k,x in pd.DataFrame(rows).groupby('branch'):
  assert x.active.iloc[-1] and x.active.iloc[:-1].mean()>=.75
  print(k,x.active.iloc[:-1].sum())
 print('PASS')
