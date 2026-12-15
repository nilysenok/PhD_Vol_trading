from score632 import *
import run618
p=load(D/'params632.csv')
o=p[(p.step==0)&(p.N>0)]
assert len(o)==2 and o.rule.eq('BW').all() and o.block.eq('2015Q2').all() and o.h.eq(22).all()
cache=load(D/'features632.csv')
seen=0
for key,days,block,ax,pack,par in run618.generate(False):
 if key['block']!='2015Q1':continue
 short={h:par[h][:,:,[0,1,2,3,5]] for h in (1,5)}
 X,stamp,tri=features(ax,days,days,short)
 assert (cache[(cache.block==key['block'])&(cache.branch==key['branch'])].sha256==sha(X)).all()
 s,v,x,r=labels(ax,days,22,X,par[22])
 assert len(np.unique(s))==24
 assert not x[:,column('BW')].any()
 print(key,'all BW 0',len(s),'W>=2',sum(x[:,1]>=2),'W=O',sum(x[:,1]>=x[:,0]))
 seen+=1
assert seen==2
