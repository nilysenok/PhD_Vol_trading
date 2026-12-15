from score657 import *
import hashlib
print(hashlib.sha256((P/'deep_657/ANALIZ.md').read_bytes()).hexdigest())
def ext(tag):
 frame=load(D/(tag+'657.csv'))
 return frame[~frame.block.str.contains('Q')]
def chk(x,eq,n):
 v=np.array(x)
 print(n,v.tolist())
 assert np.array_equal(v.round(n),np.asarray(eq))
l=ext('ledger')
g=l.pivot(index=['block','h'],columns='rule',values='loss')
chk(g.R,[.262141,.288509,.314082,.378856,.416290,.425947],6)
chk((g.XP-g.R)*1e6,[48.11,58.37,91.51,-18.33,-26.67,-24.89],2)
a=g.loc[(slice(None),22),:]
chk((a.K-a.A)*1e6,[1.50,-.66],2)
chk((a.L-a.R)*1e6,[.91,-.14],2)
assert (a.D-a.R).iloc[0]<0 and (a.Z-a.R).iloc[1]<0
d=ext('decomposition').query('h==22')
chk(d[['level','sorting','within_date']]*1e6,[[92.08,-.37,.17],[-24.31,-.50,-.41]],2)
b=ext('gains').query("parent=='XP'")
assert not b.up.sum() and not b.cost.sum()
chk(b.iloc[-1][['logpart','linear']].astype(float)*1e6,[386.20,-411.09],2)
chk(b.iloc[2].best_v*1e6,2.09,2)
c=ext('contribution').groupby(['block','h'])[['a','b','c','cost']].sum()*1e6
chk(c.iloc[[2,5]],[[91.6926,.0053,.0096,.1997],[-24.8142,.0058,-.0031,.0746]],4)
chk(c.iloc[4].b,-.1441,4)
f=ext('params')
chk(f.N,[162,490],0)
chk(f.gain*1e6,[106.14,40.35],2)
chk(f.cosK,[.99952,.99980],5)
chk(f.rmsa*1e6,[614,387],0)
chk(f[['rmsb','rmsc']]*1e6,[[.98,.22],[.46,.06]],2)
for kind in ['rmse','mae']:
 s=l.pivot(index=['block','h'],columns='rule',values=kind)
 assert (s.R<s.XP).all()
 chk(s.iloc[-1][['XP','R']]*1e4,[7.95158,7.95152] if kind=='rmse' else [2.66909,2.66843],5)
t=ext('groups').query("axis=='t'")
assert t[t.n==0].shape[0]==90 and set(t[t.n==0].key)=={'-1'}
print('t=-1 all 90 are empty. XP and R',t[t.rule.isin(['XP','R'])].to_string(index=False))
freeze=load(D/'freeze657.csv')
for key,dates,raw,axes,pack,F in generate():
 if 'Q' in key['block']:continue
 y=targets(raw,dates,22)
 mask=y>0
 weights=mask/(17*mask.sum(0))
 for code in ('R','L'):
  xp=F[22][:,:,1];p=F[22][:,:,RULES.index(code)]
  assert sha(p)==freeze[(freeze.block==key['block'])&(freeze.h==22)&(freeze.rule==code)].sha256.item()
  r=np.where(mask,y/xp,0.);d=xp/p-1
  level=(1-(weights*r).sum())*(weights*d).sum()
  sort=(weights*r).sum()*(weights*d).sum()-(weights*r*d).sum()
  cost=(weights*rho(d)).sum()
  print(key,code,level*1e6,sort*1e6,cost*1e6)
  assert abs(level)>abs(sort)+cost
print('PASS')
