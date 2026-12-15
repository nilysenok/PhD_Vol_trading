from review710 import *
import hashlib
print('SHA',hashlib.sha256((P/'deep_710/ANALIZ.md').read_bytes()).hexdigest())
f16='full';f18='T2019'
w=w.loc[[f16,f18],:]
a=load(D/'annual710.csv');a=a[a.branch==f18]
assert not a.single.any()
np.testing.assert_equal(a.groupby('year')[['requests','ready','donors','matches']].sum().values,[[4250,4222,67376,3100324],[4284,4284,68544,3256204],[4284,4284,68544,3384194],[4318,4318,69088,3458250]])
dec=load(D/'decision710.csv')
assert not dec.passed.any() and dec.outer.sum()==3 and dec.wins.sum()==1
assert set(dec[dec.outer].apply(lambda r:(r.branch,r.h,r.signal,r.wins),axis=1))=={(f18,1,'V',0),(f18,5,'V',1),(f18,22,'S',0)}
problems=[]
def check(x,target,power=6):
 x=np.array(x)*10**power
 print(x,np.rint(x))
 if not np.array_equal(np.rint(x),target):problems.append((x,target))
check(w[['XP','SR','VR','AR']],[[26219,26231,26200,26224],[28857,28847,28856,28934],[31417,31435,31539,31498],[37884,37726,37846,37933],[41626,41411,41530,41974],[42592,42238,42728,42557]],5)
for yr,vec in [(f18,[15,8,2]),(f16,[3,5,0])]:
 for ax,n,num in zip(['ticker','month','t'],[17,11,2],vec):
  t=c[(c.branch==yr)&(c.h==22)&(c.axis==ax)&(c.n>0)].pivot(index='key',columns='rule',values='dq')
  y=t.XP-t.SR;print(yr,ax,len(y),(y>0).sum(),y.idxmax(),y.idxmin())
  assert len(y)==n and (y>0).sum()==num
  if yr==f18 and ax=='ticker':assert (y.idxmax(),y.idxmin())==('MTLR','MOEX')
d=d.set_index(['branch','h','signal']);g=g[g.parent=='XP'].set_index(['branch','h','signal']);v=v.set_index(['branch','h','rule'])
def err(br,h,r):
 a=p[(p.branch==br)&(p.h==h)].set_index('rule')[['rmse','mae']]
 return (a.loc[r]-a.loc['XP'])*1.e9
s=f18,22,'SR';s0=f16,22,'SR';t=g.loc[s]
check(d.loc[s,['gain','within','between','level','cost']],[3544,4241,-50,-255,392])
check([t.best_v,t.cost],[1410,-2785])
assert t.best_v<t.gain and (t.up,t.false_up)==(1844,1288)
print('differences',err(*s).values)
np.testing.assert_allclose(err(*s),[-700,-1250],atol=25)
check(v.loc[[s0,s],['theta','rms']],[[3517,18497],[26359,17605]])
check(d.loc[s0,['level','sorting','cost']],[-176,5,6])
assert (err(*s0)>0).all() and w.loc[s0[:2],'SL']<w.loc[s0[:2],'SR']
for h in (1,5,22):
 assert v.loc[(f18,h,'VR'),'clipped']==1
 if h<22:assert (err(f18,h,'VR')<0).all()
assert (w.VR.xs(22,level='h')>w.XP.xs(22,level='h')).all()
z=d.loc[(f16,22,'VR')];y=d.loc[(f18,22,'VR')]
print('V22',z.to_dict(),y.to_dict())
assert 0<z.sorting<-z.level and 0<y.sorting<y.cost
assert err(f18,22,'VR').rmse>0 and err(f18,22,'VR').mae<0
check(d.loc[(f18,5,'AR'),['gain','sorting']],[-3478,-2860])
check(g.loc[(f18,22,'AR'),['gain','best_v']],[350,723])
assert w.loc[(f18,22),'AE']<w.loc[(f18,22),'AR']
assert w.loc[(f16,22),'SU']<w.loc[(f16,22),'SR'] and w.loc[(f18,22),'SU']>w.loc[(f18,22),'SR']
assert not problems,problems
print('ALL PASS')
