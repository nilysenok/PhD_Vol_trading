from base629 import *
from run592 import stream
import runpy,sys,io
runid=sys.argv[1]
sys.argv=['feature629.py','FEATURES_STREAM629_'+runid,'features']
fbytes=runpy.run_path('feature629.py')['check'].stdout
sys.argv=['base629.py','STREAM629_'+runid]
pbytes=compare()
assert not fail
inputs=io.BytesIO(fbytes)
forecasts=io.BytesIO(pbytes)
data=pd.read_csv(A/'certificates.csv',dtype=str).set_index(rows+['scenario'])
prev=None;checks=0
for br,blk,raw,sub,days,c in stream():
 if br!=prev:
  mem={h:[] for h in H}
  prev=br
 ax=axis(raw)
 for h in H:
  X=np.frombuffer(inputs.read(len(days)*17*7*8),dtype='<f8').reshape(-1,17,7)
  path=np.frombuffer(forecasts.read(len(days)*17*17*8),dtype='<f8').reshape(17,-1,17).transpose(1,2,0)
  certs=[];params=[]
  solve(mem[h],days[0],dict(branch=br,block=blk,h=h),params,certs)
  for rec in certs:
   row=data.loc[(br,blk,str(h),rec['rule'],str(rec['scenario']))]
   for t in ('g0','g1'):
    assert Q(rec[t])==Q(row[t]),(br,blk,h,rec['rule'],rec['scenario'],t)
    checks+=1
  if 'Q' in blk:mem[h].append(labels(ax,days,h,X,path))
assert not inputs.read(1) and not forecasts.read(1) and checks==2*len(data)
print('all author gradients rebuilt on their own frozen binary inputs and forecasts',checks,'PASS')
