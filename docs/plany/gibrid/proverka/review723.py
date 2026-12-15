from audit723 import *
def sign(x):
 return ((x>1.e-12).astype(int)-(x< -1.e-12).astype(int))
t=own('parts');p=own('profile')
a=t[t.axis=='all'].set_index(k).sort_index()[['n']+cols]
q=p.groupby(k)[['level','shape']].mean()
b=t[(t.axis=='band')&(t.key=='0')].set_index(k).sort_index()
z=t[(t.axis=='band')&(t.key=='1')].set_index(k).sort_index()
check(a.q,q.level+q['shape'])
check(a.k+a.j,a.q)
out=~a.index.get_level_values('block').str.contains('Q')
for loss in ['mae','rmse']:
 conflict=(sign(a.q)*sign(a[loss])==-1)
 net=sign(b.q)*sign(b[loss])==-1
 K=(sign(a.k)*sign(a.q))
 shape=sign(q['shape'])*sign(a.q)
 for group in (out,~out):
  kept=group&conflict
  print(loss,'outer',group is out,'n',sum(group),'conflict',sum(kept),'stable no band',sum(kept&net),'K sign counts',K.loc[kept].value_counts().to_dict(),'shape sign counts',shape.loc[kept].value_counts().to_dict())
print(pd.concat([a,q,z[['n','q']].add_suffix('_zone')],axis=1).loc[out].to_string(float_format='%.10f'))
print('band n',z.loc[out].n.sum(),a.loc[out].n.sum(),z.loc[~out].n.sum(),a.loc[~out].n.sum())
for (br,block,h,rule),row in a[out].iterrows():
 r=t[(t.branch==br)&(t.block==block)&(t.h==h)&(t.rule==rule)]
 days=r[r.axis=='date'].set_index('key')
 byname=r[r.axis=='ticker'].set_index('key')
 month=r[r.axis=='month'].set_index('key')
 print(block,h,rule,'remove',sum(sign(row.q-days.q)*np.sign(row.q)==-1),'Q+',sum(sign(byname.q)>0),sum(sign(month.q)>0),'vmax',days.q.idxmax(),days.q.max(),'vmin',days.q.idxmin(),days.q.min())
print('PASS')
