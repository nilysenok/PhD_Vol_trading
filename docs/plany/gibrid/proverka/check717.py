from run717 import *
seal('FREEZE717.txt')
by=['branch','block','h','channel']
summary,names,daily=[load(D/f'{tag}717.csv') for tag in ('summary','names','daily')]
x=summary.set_index(by,verify_integrity=True).sort_index()
day=daily.groupby(by).mean(numeric_only=True)
pd.testing.assert_frame_equal(x[day.columns],day,atol=1e-14,rtol=0)
assert x.dates.equals(daily.groupby(by).size())
nn=names.assign(won=(names.qp_lo>1e-10)&(names.gp_lo>1e-10)).groupby(by)
assert nn.won.sum().equals(x.names)
for k in ('unknown_x','unknown_j','pairs'):assert nn[k].sum().equals(x[k])
assert (((x.qp_lo>1e-10)&(x.gp_lo>1e-10)).astype(int)==x.win).all()
for z in [x.reset_index(),names,daily]:
 assert (z.loc[z.channel=='A',['dir_lo','dir_hi']].abs()<=1.e-14).all().all()
 for lab in ['qp','qg','gp','dir','sym']:assert (z[lab+'_lo']<=z[lab+'_hi']).all()
 assert (z.qp_lo+1.e-14>=z.qg_lo+z.gp_lo).all()
 assert (z.qp_hi-1.e-14<=z.qg_hi+z.gp_hi).all()
 assert (z.qp_lo+1.e-14>=z.dir_lo+z.sym_lo).all()
 assert (z.qp_hi-1.e-14<=z.dir_hi+z.sym_hi).all()
print('non-active',len(x[x.active==0]),'floored J uncertainty',x.unknown_j.sum())
print('nonzero bounds', (x.qp_lo!=x.qp_hi).sum())
print('PASS')
