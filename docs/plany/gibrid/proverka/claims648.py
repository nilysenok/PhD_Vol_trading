from score648 import *
print(hashlib.sha256((P/'deep_648/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'648.csv'))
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
assert not d.outer.any() and not d.passed.any() and d.wins.sum()==1 and d[(d.branch=='T2019')&(d.signal=='A')&(d.h==1)].wins.item()==1
assert get('support').active.sum()==126
t=loss.xs(22,level='h')*1e6
z=c.set_index(['block','h','signal'])
n16=names('2016',22);n18=names('2018',22)
cmp=[[r[chan+ctrl]-r[chan+'R'] for ctrl in 'LEGUC'] for _,r in t.iterrows() for chan in 'SVA']
print('vs L E G U C',cmp)
f=external('graph')
for key,v in f[f.h==22].groupby(['block','signal']):
 norm=lambda p:np.sqrt((v[p+'0']**2+v[p+'1']**2).sum())
 diff=lambda p:np.sqrt(sum(((v['R'+j]-v[p+j])**2).sum() for j in ['0','1'])/norm('R')**2)
 print(key,'E/R',norm('E')/norm('R'),'L/R',norm('L')/norm('R'),'relR-E',diff('E'),'relR-L',diff('L'))
check(delta,[[-25.54,-261.52,-103.07],[.82,258.77,-668.28],[-2792.30,137.95,-1298.87],[368.93,-147.52,69.45],[-672.65,-1103.79,-554.96],[-1004.71,-121.59,-244.73]])
check(np.array(cmp)[:,:4],[[15.87,221.58,3296.36,-2775.98],[-3.56,-117.34,-257.66,178.07],[282.89,1130.77,8792.1,-1315.56],[-.20,92.48,946.07,516.53],[12.78,61.04,140.77,374.13],[57.98,790.69,2887.38,-880.92]])
check((loss.AR-loss.AL).loc['2018',1]*1e6,467.98)
assert (names('2018',1).loc['ticker'].AR>0).sum()==13
check([(names(y,5).loc['ticker'].VR>0).sum() for y in ['2016','2018']],[12,2])
check(c[(c.signal=='SR')&(c.h==22)][['within_date','between_date']]*1e6,[[-549.29,-435.8],[521.60,-1109.34]])
assert (n16.loc['t'].SR<0).all() and n18.loc['t'].SR['1']>0
check(n18.loc['month'].SR['2018-03'],-1997.80)
assert (n16.loc['t'].VR>0).all()
for frame,num in [(n16,[9,11]),(n18,[4,7])]:
 check([(frame.loc[g].VR>0).sum() for g in ['month','ticker']],num)
check(c[(c.signal=='VR')&(c.h==22)][['within_date','cost']]*1e6,[[150.53,4.49],[-37.68,30.67]])
check(z.loc[('2018',22,'VR'),'between_date']*1e6,-115.76)
check(c[(c.signal=='AR')&(c.h==22)].sorting*1e6,[-171.96,-161.04])
check(g[g.signal=='AR'][['false_up','up']],[[1881,2481],[1378,1930]])
check([(n18.loc[g].AR>0).sum() for g in ['month','ticker']],[7,9])
check([n18.loc['month'].AR['2018-03'],n18.loc['t'].AR['0'],n16.loc['ticker'].AR.MTLR,n18.loc['ticker'].AR.MTLR],[-471.09,-313.77,211.39,-190.06])
check(a[a.rule.isin(['XP','SR','VR','AR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.859912,3.049745],[4.832786,3.026952],[4.84717,3.041571],[7.951576,2.669094],[7.951843,2.661399],[7.952366,2.672473],[7.951708,2.667822]],6)
p=external('params')
assert not p[(p.h==22)&p.rule.str.endswith('R')].capped.any()
print('PASS')
check(np.array(cmp)[:,4],[-2427.14,387.77,-1356.,2701.86,4255.74,-61.75])
print('five controls PASS')
