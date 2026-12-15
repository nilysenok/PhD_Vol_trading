from run712 import *
seal('FREEZE712.txt')
def ext(tag):
 x=load(D/f'{tag}712.csv')
 return x[~x.block.str.contains('Q')]
x=ext('summary');names=ext('names');daily=ext('daily')
print(x[['block','h','channel','pairs','unknown_x','unknown_z','q_lo','p_lo','r_lo','qp_lo','qp_hi','qr_lo','rp_lo','price','names']].to_string(index=False,float_format='%.10f'))
for (b,h,ch),a in daily.groupby(['block','h','channel']):
 byname=names[(names.block==b)&(names.h==h)&(names.channel==ch)].set_index('ticker').qp_lo
 monthly=a.groupby(a.date.str.slice(0,7)).qp_lo.mean()
 print(b,h,ch,'months',(monthly>0).sum(),len(monthly),'negative days',(a.qp_lo<0).sum(),len(a),'negative contribution',a.qp_lo.clip(upper=0).mean(),'best',byname.idxmax(),byname.max(),'worst',byname.idxmin(),byname.min())
q=load(D/'summary712.csv')
assert len(q)==162 and q.pairs.sum()+q.missing.sum()==q.requests.sum()
cols=['forecast_sha','pair_sha']
a=q[q.block.str.startswith('2015')].set_index(['branch','block','h','channel'])
pd.testing.assert_frame_equal(a.loc['full',cols].sort_index(),a.loc['T2019',cols].sort_index(),check_exact=True)
print('totals',q[['requests','pairs','unknown_x','unknown_z','missing']].sum())
print('unknown blocks',q[q.unknown_z>0].groupby('block').size())
print('PASS')
