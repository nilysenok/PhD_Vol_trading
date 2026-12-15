from audit687 import *
if __name__=='__main__':
 enforce('PREFREEZE687.txt');enforce('SYNTH687.txt')
 assert 'support PASS 18' in (D/'AUDIT687_0.txt').read_text()
 rws=[];coeff=[];info=[];base=[];stamps=[];seen={};prior=None
 for key,row,stamp,axes,v,ok,F,W in archive():
  base.append(row);stamps.append(stamp)
  assert pd.DataFrame([stamp]).to_csv(index=False).splitlines()[1]==(D/'signatures687.csv').read_text().splitlines()[len(stamps)]
  if not ok.any():prior=None;continue
  assert row['active']
  r=outcomes(axes,v[ok],F[ok])
  if prior is not None:np.testing.assert_equal(prior,r[:len(prior)])
  prior=r
  stats,g=geometry(r,W[ok])
  info.append(dict(**key,r=sha(r),g=sha(g)))
  for k,ch in enumerate(CH):
   rec=stats[k]
   for src,dst in zip(['name','resid','one','x','z','u'],['identity','interaction','w0','wx','wz','wu']):rec[dst]=rec.pop(src)
   rws.append(dict(**key,**rec))
   for i,n in enumerate(NAMES):
    for j,h in enumerate(H):
     coeff.append(dict(**key,channel=ch,ticker=n,h=h,**dict(zip(['g0','gx','gz','gu'],g[k,i,j]))))
  if 'Q' in key['block']:assert seen.setdefault(key['block'],(sha(r),sha(g)))==(sha(r),sha(g))
 assert pd.DataFrame(base).to_csv(index=False)==(D/'support687.csv').read_text()
 assert pd.DataFrame(INPUT).to_csv(index=False)==(D/'source687.csv').read_text()
 for tag,x in [('geometry',rws),('gradient',coeff),('repeat',info)]:pd.DataFrame(x).to_csv(D/(tag+'687.csv'),mode='x',index=False)
 print('PASS',len(rws),len(coeff))
