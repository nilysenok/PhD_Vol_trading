from review719 import *
from math import log1p
frozen('FREEZE719.txt')
text=(P/'deep_719/ANALIZ.md').read_bytes();print(hashlib.sha256(text).hexdigest())
dec=load(D/'decision719.csv')
assert not dec[['wins','outer','passed']].to_numpy().any()
err=[]
def check(z,a):
 print(z,a)
 if not np.all(a):err.append(z)
for row in text.decode().split('```')[1].strip().splitlines()[1:]:
 y,ch,x0,c0,f0,t0,names=row.split()
 r='20'+y
 tab=p[(p.h==22)&(p.block==r)].set_index('rule')
 names0=dec.loc[(dec.branch==tab.branch.iloc[0])&(dec.h==22)&(dec.signal==ch),'names'].item()
 res=[f'{tab.loss[q]:.6f}'.replace('.',',') for q in ['XP',ch+'C',ch+'F',ch+'T']]
 check((y,ch,res,names0),res==[x0,c0,f0,t0] and names0==int(names))
for yr in ('2016','2018'):
 first=yr=='2016'
 t=w.loc['full' if first else 'T2019']
 check('ST signs',((t.ST-t.XP).iloc[:2]*(1 if first else -1)<0).all())
 check('AT signs',t.AT[1]<t.XP[1] and t.AT[5]>t.XP[5])
 l=t.loc[22]
 check('AD',round(l.AD,6)==(.316325 if first else .424242))
 check('rank',l.SF>l.ST>l.SC>l.XP and l.VC>l.VT>l.VF and (l.VF>l.XP)==first and l.AF<l.AT<l.AC<l.XP)
 K=v[(v.h==22)&(v.block==yr)&(v.channel=='V')].K
 check('K',(K.min(),K.max())==((.6875,.9375) if first else (4.5625,5.125)))
 tab=p[(p.h==22)&(p.block==yr)].set_index('rule')
 e=tab.loc[['ST','VT','AT'],['rmse','mae']].sub(tab.loc['XP',['rmse','mae']],axis=1).to_numpy(dtype=float)
 print(e)
 check('loss',np.all(abs(e)<2e-7) and np.array_equal(np.sign(e),np.repeat([[1],[1 if first else -1],[-1]],2,axis=1)))
 r=c[(c.h==22)&(c.block==yr)&(c.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 a=r.XP-r.AT;b=(r.XP-r.VT).xs('ticker')
 check('names',b.idxmin()=='MTLR' and b.idxmax()=='RTKM')
 check('months',(a.xs('t')>0).all() and (a.xs('month')>0).sum()==(5 if first else 7))
 k=g[(g.block==yr)&(g.h==22)&(g.parent=='XP')].set_index('signal')
 if first:
  check('AT day',round(k.best_v.AT,8)==.00000394 and round(k.gain.AT,8)==.00000333)
 else:
  check('VT day',round(k.best_v.VT,7)==.0000343 and round(k.gain.VT,7)==.0000499)
  check('VT raises',k.up.VT==2505 and k.false_up.VT==1770)
  a=d[(d.h==22)&(d.block==yr)&(d.signal=='ST')].iloc[0]
  print(a.to_dict())
  check('split',round(a.level,6)==.000006 and round(a.sorting,6)==-.000503 and round(a.cost,6)==.000020 and abs(a.within)>abs(a['between']))
assert round((.05-log1p(.05))/10,6)==.000121
assert 161428+1242==162670
assert not err,err
print('ALL PASS')
