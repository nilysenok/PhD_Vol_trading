from score663 import *
print(hashlib.sha256((P/'deep_663/ANALIZ.md').read_bytes()).hexdigest())
def ext(tag):
 t=load(D/(tag+'663.csv'))
 return t[~t.block.str.contains('Q')]
def chk(x,ref,n=0):
 print(x,ref)
 assert np.array_equal(np.round(x,n),ref)
for tag in [D/'freeze663.csv',P/'early_663/ledger.csv']:
 a=load(tag).pivot(index=['branch','block','h'],columns='rule',values='sha256')
 print(tag,(a.VE==a.VL).sum())
 if 'early' in str(tag):assert (a.VE==a.VL).sum()==6
v=ext('variation')
chk(v.groupby('block').nonzero.min().values,[3595,3836])
a=ext('params').query('h==22 and rule in ["SR","VR","AR"]')
assert (a.ready==a.changed).all() and not a.capped.any()
f=ext('ledger').pivot(index=['block','h'],columns='rule',values='loss')
for s,ref in [('SR',[-309,24,15,36,62,-520]),('VR',[-665,-424,-1379,169,-1068,-864]),('AR',[409,14,-449,-14,2,-19])]:
 chk((f.XP-f[s]).values*1e6,ref)
l=ext('ledger').query('h==22 and rule in ["XP","SR","AR"]').sort_values(['block','rule'])
chk(l[['rmse','mae']].values*1e4,[[4.83589,3.03032],[4.8351,3.03306],[4.83343,3.02621],[7.9516,2.66893],[7.95196,2.66768],[7.95158,2.66909]],5)
z=ext('decomposition').query('h==22')
print(z[['block','signal']],z[['level','sorting','cost','within_date','between_date','gain']]*1e6)
chk(z[z.signal=='VR'].between_date.values*1e6,[462.62,-690.33],2)
assert (z[z.block=='2018'].level+z[z.block=='2018'].sorting<0).all()
print('PASS')
