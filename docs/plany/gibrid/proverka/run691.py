from pre691 import *
def output():
 records=[];channels=[]
 snapshots=pd.read_csv(D/'stamps691.csv',dtype=str).to_dict('records')
 for j,(row,stamp,axes,t,f,idx,u) in enumerate(restore()):
  assert stamp==snapshots[j]
  if not len(t):continue
  Y=np.empty_like(f)
  for i,(days,y) in enumerate(axes):
   pos=days.searchsorted(t)
   np.testing.assert_equal(days[pos],t)
   for k,h in enumerate(H):
    src=days.searchsorted(u[idx[:,i,k]])
    np.testing.assert_equal(src+h,pos)
    Y[:,i,k]=y[src+h]
  np.testing.assert_equal(Y[:,:,0],Y[:,:,1]);np.testing.assert_equal(Y[:,:,0],Y[:,:,2])
  years=t.astype('datetime64[Y]').astype(str)
  segments=['all'] if 'Q' in row['block'] else ['all']+sorted(set(years))
  for segment in segments:
   use=years==segment if segment!='all' else np.ones(len(t),bool)
   key=dict(branch=row['branch'],block=row['block'],segment=segment,n=use.sum())
   m,c=analyse(Y[use,:,0],f[use])
   records.append(dict(**key,**m))
   for a,(x,y) in c.items():
    for i,name in enumerate((*NAMES,'all')):
     ix=slice(i,i+1) if i<17 else slice(None)
     v=stats(x[:,ix],y[:,ix])
     channels.append(dict(**key,channel=a,ticker=name,**v))
   print(key,flush=True)
 assert len(records)==20 and len(channels)==1080
 write('energy',records);write('pairs',channels)
 print('PASS')
if __name__=='__main__':
 assert 'support PASS 18' in (D/'AUDIT691_0.txt').read_text()
 output()
