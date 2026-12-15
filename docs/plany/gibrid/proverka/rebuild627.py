from base627 import *
from run592 import stream
import runpy,sys,io
runid=sys.argv[1]
sys.argv=['feature627.py','FEATURES_STREAM627_'+runid,'features']
fbytes=runpy.run_path('feature627.py')['check'].stdout
sys.argv=['base627.py','STREAM627_'+runid]
pbytes=compare()
assert not fail
inputs=io.BytesIO(fbytes)
forecasts=io.BytesIO(pbytes)
data=pd.read_csv(A/'certificates.csv',dtype=str).set_index(rows)
prev=None;checks=0
for br,blk,raw,sub,days,c in stream():
 if br!=prev:
  mem={h:[] for h in H}
  prev=br
 ax=axis(raw)
 for h in H:
  X=np.frombuffer(inputs.read(len(days)*17*7*8),dtype='<f8').reshape(-1,17,7)
  path=np.frombuffer(forecasts.read(len(days)*17*20*8),dtype='<f8').reshape(20,-1,17).transpose(1,2,0)
  certs=[];params=[]
  solve(mem[h],days[0],dict(branch=br,block=blk,h=h),params,certs)
  for rec in certs:
   row=data.loc[(br,blk,str(h),rec['rule'])]
   for j in range(3):
    for k,t in enumerate('xy'):
     assert Q(rec[t+str(j)])==Q(row['g'+str(j)+str(k)]),(br,blk,h,rec['rule'],j,k)
     checks+=1
  if 'Q' in blk:mem[h].append(labels(ax,days,h,X,path))
assert not inputs.read(1) and not forecasts.read(1) and checks==1944
print('all author gradients rebuilt on their own frozen binary inputs and forecasts',checks,'PASS')
