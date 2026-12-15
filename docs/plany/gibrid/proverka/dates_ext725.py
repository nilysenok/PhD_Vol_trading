from score_fixed725 import *
frozen('FREEZE725.txt')
out=[]
for meta,dates,block,axes,pack,F in generate():
 for h in H:
  y=targets(block,dates,h)
  ok=y>0
  ends=np.full(ok.shape,np.datetime64('NaT','D'))
  for j,(d,v) in enumerate(axes):
   u=dates[ok[:,j]]
   ends[ok[:,j],j]=d[d.searchsorted(u)+h]
  base=F[h][:,:,1]
  ratio=np.where(ok,y/base,1.)
  for ch in CH:
   r=np.where(ok,y/F[h][:,:,RULES.index(ch)],1.)
   loss=((ratio-np.log(ratio))-(r-np.log(r)))/(17*ok.sum(0))
   s=fsum(loss.ravel())
   v=np.unique(ends[ok])
   pieces=np.array([fsum(loss[ends==k]) for k in v])
   assert abs(s-fsum(pieces))<1e-13
   out.append(dict(**meta,h=h,rule=ch,n=len(v),win=int((pieces>0).sum()),worst=str(v[pieces.argmin()]),contribution=pieces.min(),without=s-pieces.min(),changes=int((np.sign(s-pieces)!=np.sign(s)).sum())))
write('dates_ext',out)
print('PASS',len(out))
