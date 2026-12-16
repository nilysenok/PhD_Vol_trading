"""Compare all independently generated forecasts in their signed stream order."""
import sys,subprocess,io,contextlib
import numpy as np
import release824 as independent
assert len(sys.argv)==2
result=subprocess.run([sys.executable,'-W','error','-m','models_v2.gl3v.gibrid.screen824','--check','--release','--stream'],cwd=independent.repo,stdout=subprocess.PIPE,check=True)
buffer=result.stdout
assert len(buffer)==6160800
pos=0;worst=0.;relative=0.;total=0
for meta,s,f,*_ in independent.generate():
 for j,rule in enumerate(independent.rules):
  expected=f[:,:,j]
  count=expected.size
  actual=np.frombuffer(buffer,dtype='<f8',count=count,offset=pos).reshape(expected.shape)
  pos+=expected.nbytes
  delta=abs(actual-expected)
  assert (delta<=1.e-11).all() and (delta<=1.e-11*abs(expected)).all(),(meta,rule,delta.max())
  worst=max(worst,float(delta.max()));relative=max(relative,float((delta/abs(expected)).max()));total+=count
assert pos==len(buffer)
print('PASS stream',total,'absolute',worst,'relative',relative)
