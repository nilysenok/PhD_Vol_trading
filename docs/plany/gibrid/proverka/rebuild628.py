from base628 import *
from run592 import stream
import runpy,sys,io
runid=sys.argv[1]
sys.argv=['feature628.py','FEATURES_STREAM628_'+runid,'features']
fbytes=runpy.run_path('feature628.py')['check'].stdout
sys.argv=['base628.py','STREAM628_'+runid]
pbytes=compare()
assert not fail
inputs=io.BytesIO(fbytes)
forecasts=io.BytesIO(pbytes)
data=pd.read_csv(A/'certificates.csv',dtype=str).set_index(rows)
prev=None;checks=0
for br,blk,raw,sub,days,c in stream():
 if br!=prev:
  mem=[]
  prev=br
 ax=axis(raw)
 path={}
 certs=[];params=[]
 solve(mem,days[0],dict(branch=br,block=blk),params,certs)
 for h in H:
  X=np.frombuffer(inputs.read(len(days)*17*7*8),dtype='<f8').reshape(-1,17,7)
  if h!=1:np.testing.assert_array_equal(X,prevX)
  prevX=X
  path[h]=np.frombuffer(forecasts.read(len(days)*17*20*8),dtype='<f8').reshape(20,-1,17).transpose(1,2,0)
  for rec in certs:
   row=data.loc[(br,blk,str(h),rec['rule'])]
   for j in range(3):
    for k in range(rec['dim']):
     f='g'+str(j)+str(k)
     assert Q(rec[f])==Q(row[f]),(br,blk,h,rec['rule'],j,k)
     checks+=1
 if 'Q' in blk:mem.append(labels(ax,days,X,path))
assert not inputs.read(1) and not forecasts.read(1) and checks==4860
print('all author gradients rebuilt on their own frozen binary inputs and forecasts',checks,'PASS')
