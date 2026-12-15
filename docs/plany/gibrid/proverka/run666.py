from core666 import *
def pre():
 assert 'Ran 11 tests' in (D/'TEST666_1.txt').read_text() and '\nOK\n' in (D/'TEST666_1.txt').read_text()
 designs=['fixed','visible','hidden']
 stats,cells=synthetic()
 save('synthetic',[dict(design=designs[q['design']],mass=q['mass'],truth=q['actual'],v=q['v'],w=q['w'],brier_v=q['v_error'],brier_w=q['w_error'],max_gap=q['max_gap']) for q in stats])
 save('calibration',[dict(design=designs[t],seen=n,k=k,mass=q['mass'],truth=q['actual']/q['mass'],v=q['v']/q['mass'],w=q['w']/q['mass']) for (t,n,k),q in sorted(cells.items())])
def slice_stats(flags,vs,ok):
 z=flags&ok[:,:,None]
 for i,t in enumerate(NAMES+('ALL',)):
  keys=slice(None) if t=='ALL' else slice(i,i+1)
  a=z[:,keys]
  assert (np.diff(a.astype(int),axis=2)>=0).all()
  counts={m:int(a[:,:,j].sum()) for j,m in enumerate('CSVU')}
  nd={m+'_days':int(a[:,:,j].any(axis=1).sum()) for j,m in enumerate('CSVU')}
  chosen=z[:,:,2]&~z[:,:,1]
  assert counts['V']-counts['S']==chosen[:,keys].sum()
  sel=np.zeros_like(chosen);sel[:,keys]=chosen[:,keys]
  ps=[vs[b][k] for b,k in zip(*np.where(sel))]
  yield t,dict(**counts,**nd,v_sum=sum((v for v,w in ps),F(0)),w_sum=sum((w for v,w in ps),F(0)),diff_sum=sum((abs(v-w) for v,w in ps),F(0)))
def history():
 assert all(x.endswith('OK') for x in subprocess.check_output(['shasum','-a','256','-c','PRE666.txt'],cwd=D).decode().splitlines())
 covered=[];interval=[];dates=[];common={}
 for br,y in [('full',2016),('T2019',2018)]:
  raw=read(y)
  data=raw[raw.date.dt.year<y].copy()
  del raw
  accum=defaultdict(Counter)
  for per in pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'):
   key=dict(branch=br,block=str(per))
   cut=data.loc[data.date<=per.end_time].copy()
   frame=cut[cut.date>=per.start_time]
   days=np.unique(frame.date.to_numpy('datetime64[D]'))
   full,x=statuses(cut,np.datetime64((per+1).start_time,'D'))
   take=full.searchsorted(days)-1
   assert (full[take]<days).all() and (take>=0).all()
   states=x[take];records=[limits(r) for r in states]
   flags=np.stack([r[0] for r in records]);vs=[r[1] for r in records]
   np.testing.assert_array_equal(flags[:,:,0].all(1),(states>=0).all(1))
   counts=np.asarray([r[2] for r in records])
   K,M,lo,hi,jl,ju=counts.T
   interval.append(dict(**key,days=len(days),missing=(M>0).sum(),lo=lo.sum(),hi=hi.sum(),joint_lo=jl.sum(),joint_hi=ju.sum(),tighter=((jl>lo)|(ju<hi)).sum()))
   for j,s in enumerate(days):
    digest=sha256(states[j].astype('i1').tobytes()+flags[j].tobytes()+counts[j].astype('<i8').tobytes()+repr(vs[j]).encode()).hexdigest()
    assert common.setdefault(s,digest)==digest
    dates.append(dict(**key,s=s,d=full[take[j]],sha=digest))
   for j in [0,-1]:
    date=pd.Timestamp(days[j])
    copy=data.copy()
    copy.loc[copy.date>=date,'rv']=0
    for test in (data[data.date<date].copy(),copy):
     d,row,(mask,v,b)=past(test,days[j])
     assert d==full[take[j]] and v==vs[j]
     np.testing.assert_array_equal(row,states[j])
     np.testing.assert_array_equal(mask,flags[j]);np.testing.assert_array_equal(counts[j],b)
   for h in [1,5,22]:
    observed=eligible(frame,days,h)
    for t,q in slice_stats(flags,vs,observed):
     accum[h,t].update(q)
     for label,tot in [('Q',q),('YTD',accum[h,t])]:
      covered.append(dict(**key,h=h,ticker=t,scope=label,**tot))
   print(br,per,len(days),interval[-1]['tighter'])
 for tag,rows in [('coverage',covered),('bounds',interval),('dates',dates),('input',INPUT)]:
  save(tag,rows);print(tag,len(rows))
if __name__=='__main__':history()
