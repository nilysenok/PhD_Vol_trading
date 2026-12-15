from score656 import *
def get(tag):return load(D/(tag+'656.csv'))
p=get('params');g=get('graph');cal=get('opened')
assert (cal.d<cal.s).all() and (g.seen>=g.nonzero).all() and (g.seen<=51).all()
assert (g.peaks==(g.nonzero+3)//4).all() and (g.ready==(g.partners>=8)).all()
assert ((g.positions>=g.segments*2)&(g.positions<=g.segments*16)).all()
assert ((g.partners<=g.segments)&(g.segments<=3*g.partners)&(g.partners<=16)).all()
for field in ('positions','partners','segments'):
 totals=g.groupby(['branch','block','s'])[field].sum()
 assert (totals%2==0).all()
for y,t in g.groupby(['block','branch']):
 print(y,len(t),t.ready.sum(),t.partners.sum(),t.segments.sum(),t.positions.sum(),t.partners.mean()/16,t.segments.mean()/48,t.positions.mean()/768,t.peaks.sum())
print('all',len(g),g.ready.sum(),'not ready positive',sum((g.ready==0)&(g.positions>0)))
print('kkt',p.kkt.max(),'capped',p.capped.sum())
# A one-sided rotation has a direction even before normalisation.
a=np.array([1.,0.,0.,0.]);b=np.array([0.,1.,1.,0.])
P=lambda x,y:sum(x*y)
Q=lambda x,y:sum(x)*sum(y)/len(x)
L=lambda x,y:P(x,np.roll(y,-1))-Q(x,y)
assert P(a,b)==P(b,a) and Q(a,b)==Q(b,a)
assert L(a,b)==.5 and L(b,a)==-.5 and sum(a)!=sum(b)
print('asymmetric controls L,C',L(a,b),L(b,a),sum(a),sum(b))
print('PASS')
