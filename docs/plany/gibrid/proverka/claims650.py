from score650 import *
print(hashlib.sha256((P/'deep_650/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'650.csv'))
def external(tag):
 t=get(tag);return t[~t.block.str.contains('Q')]
def check(x,target,d=2):
 print('check',x,target)
 np.testing.assert_array_equal(np.around(np.asarray(x),d),target)
l=get('ledger');assert len(l)==1242 and l.n.sum()==1572786 and l.days.sum()*17==1771230
loss=external('ledger').pivot(index=['block','h'],columns='rule',values='loss')
delta=(loss[['SR','VR','AR']].rsub(loss.XP,axis=0)*1e6)
print(delta)
b=get('groups')
def names(y,h):
 t=b[(b.block==y)&(b.h==h)&(b.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 return t[['SR','VR','AR']].rsub(t.XP,axis=0)*1e6
g=external('gains')
g=g[(g.h==22)&(g.parent=='XP')]
a=external('ledger');a=a[a.h==22]
c=external('decomposition')
d=get('decision')
assert not d.passed.any() and d.outer.sum()==1 and d.wins.sum()==2
assert d[d.outer][['branch','h','signal','names','wins']].values.tolist()==[['T2019',1,'S',13,0]]
assert get('support').active.sum()==126
check(delta,[[85.74,92.50,154.78],[-709.93,-895.93,-462.74],[-884.83,-1824.19,28.09],[3007.51,1605.51,1254.92],[-5530.73,-5737.15,-571.32],[-3496.04,-6391.94,-3252.52]])
geo=[]
f=external('graph')
for (block,h),v in f[f.model=='full'].groupby(['block','h']):
 assert (v.n=={'2016':341,'2018':845}[block]).all() and (v.q==1).all()
 geo.append([np.linalg.norm(v[a]-v[b])/np.linalg.norm(v[b]) for a,b in zip('OPT',['O1','P2','T2'])])
 if h==1:assert not v.external.any()
check(geo,[[.355939,0,0],[.493931,1.730843,1.303973],[.494534,1.900421,1.422823],[.470235,0,0],[.743598,2.296528,1.754612],[.747632,2.622894,1.980488]],6)
for file in [D/'freeze650.csv',P/'early_650/ledger.csv']:
 sh=load(file).pivot(index=['branch','block','h'],columns='rule',values='sha256')
 for group in [['SE','VE','AE'],['SU','VU','AU'],['VG','SR']]:assert (sh[group].nunique(axis=1)==1).all()
o=get('opened')
assert np.array_equal(o.m,[bin(int(x)).count('1') for x in o.above])
print(o.groupby(['block','branch','h']).m.agg(['min','max','sum']).loc[['2016','2018']])
print('all m',o.m.sum(),'no h repeat',o[o.h==1].m.sum(),'ready',o.ready.sum(),'map err',o.res.max())
z=c.set_index(['block','h','signal'])
n16=names('2016',22);n18=names('2018',22)
print(n18.loc['t'],n16.loc['t'],n18.loc['month'])
print(z[['within','between','sorting','level','cost']]*1e6)
print(g.set_index(['block','signal']).T)
def row(y,ch='SR',h=22):return z.loc[str(y),h,ch].drop('branch').astype(float)*1e6
s=row(2018,h=1)
check([s.within_date,s.between_date],[435.59,4101.22])
check(((loss.SL-loss.SR)*1e6).xs(1,level=1),[-21.47,6.33])
check(row(2018)[['within_date','between_date','cost']],[538.69,-2566.69,1259.29])
check(row(2016)[['within_date','between_date']],[-117.35,365.60])
assert n16.loc[('t','1'),'SR']<0 and n18.loc[('t','1'),'SR']<0
check(n18.loc[('month','2018-03'),['SR','VR']],[-4831.80,-7103.83])
t=loss.xs(22,level='h')*1e6
check(t.VR-t.SR,[939.36,2895.90])
check(row(2016,'VR')[['sorting','level','cost']],[800.47,-1396.24,1228.41])
check(row(2018,'VR')[['between_date','within_date']],[-3772.79,134.99])
assert (n18.loc['t'][['VR','AR']]<0).all().all() and (n18.loc['ticker'].VR>0).sum()==2
r=g.set_index(['block','signal'])
v=r.loc['2018','VR']
assert v.up==1772 and v.false_up==1268
check(v.cost*1e6,-8670.03)
check(t.VC-t.VR,[-365.93,3965.53])
assert (n16.loc['ticker'].AR>0).sum()==10 and (n16.loc['month'].AR>0).sum()==5 and (t.AR>t.AL).all()
check(row(2016,'AR')[['sorting','level','cost']],[235.21,-138.51,68.61])
check([r.loc[('2016','AR'),'best_v']*1e6,n18.loc[('ticker','MTLR'),'AR']],[270.35,-1615.77])
check(a[a.rule.isin(['XP','SR','VR','AR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.843200,3.043685],[4.855038,3.063855],[4.837234,3.032023],[7.951576,2.669094],[7.957895,2.663703],[7.965578,2.670926],[7.959131,2.678427]],6)
check(r.loc[('2018','SR'),['linear','logpart']].astype(float)*1e6,[-5553.87,2057.83])
p=external('params')
assert not p[(p.h==22)&p.rule.str.endswith('R')].capped.any()
print('PASS')
