from run598 import *
import sys
own=pd.read_csv(D/'profiles598.csv',dtype={'block':str})
audit=[];fail=0;worst=0.;peak=0.;i=0;n=0
for meta,dates,block,axes,pack,F,full in generate(False):
 for label,z in full.items():
  row=own.iloc[i]
  assert (row.branch,row.block,row.rule,row.days)==(*meta.values(),label,len(dates))
  assert sha(z)==row.sha256 and z.shape==(len(dates),17,23)
  buf=sys.stdin.buffer.read(z.size*8)
  if len(buf)!=z.size*8:raise EOFError((i,meta,label,len(buf)))
  a=np.frombuffer(buf,dtype='<f8').reshape(z.shape)
  err=abs(z-a);tol=1e-14+1e-10*abs(a)
  bad=~(err<=tol)
  count=int(bad.sum())
  if count:
   for j,k,h in zip(*np.where(bad)):
    print('FAIL',i,meta,label,dates[j],NAMES[k],h+1,z[j,k,h],a[j,k,h])
  worst=max(worst,float(err.max()));peak=max(peak,float((err/tol).max()));fail+=count
  audit.append(dict(**meta,rule=label,n=z.size,sha256=sha(a),diff=err.max(),fraction=(err/tol).max(),exceeded=count))
  n+=z.size;i+=1
 print('verified',meta,i,n,worst,fail,flush=True)
assert i==180 and not sys.stdin.buffer.read(1)
write('received',audit)
print('totals',i,n,worst,peak,fail)
assert not fail
print('PASS')
