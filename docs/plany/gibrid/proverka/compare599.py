"""K602 stream comparison. All author exports read only after independent freeze."""
from score599 import *
import gzip
A=P/'early_599'
fail=[]
def table(label,left,right,keys):
 assert sorted(left.columns)==sorted(right.columns),(label,left.columns,right.columns)
 for frame in left,right:assert not frame.duplicated(keys).any()
 x=left.set_index(keys).sort_index();y=right.set_index(keys).sort_index()
 if label=='groups':
  gap=x.loc[x.index.difference(y.index)]
  print('own additional empty groups',len(gap))
  assert (gap.n==0).all() and (gap.dq==0).all()
  x=x.loc[x.index.intersection(y.index)]
 assert x.index.equals(y.index),(label,x.index.difference(y.index),y.index.difference(x.index))
 for col in x.columns:
  a=x[col].values;b=y[col].values
  if label=='params' and col=='norm':
   assert x.norm.max()<=1e-9 and y.norm.max()<=1e-9
   assert np.array_equal(np.isnan(a),np.isnan(b))
   print('norm limits',x.norm.max(),y.norm.max())
   continue
  elif a.dtype.kind=='f':
   err=~np.isclose(a,b,rtol=1e-10,atol=1e-11,equal_nan=True)
   print(label,col,len(a),'max',np.nanmax(abs(a-b)),'fail',err.sum())
  else:err=a!=b
  for i in np.flatnonzero(err):
   data=(label,col,x.index[i],a[i],b[i]);print('DIFF',data);fail.append(data)
 print(label,'rows',len(x),'fields',x.size,'cumulative errors',len(fail))

def compare():
 local=load(D/'freeze599.csv')
 author=load(A/'ledger.csv')
 assert local[rows+['days']].equals(author[rows+['days']])
 check=load(P/'early_592/ledger.csv')
 xp=author[author.rule.isin(('B','XP'))].reset_index(drop=True)
 xp0=check[check.rule.isin(('B','XP'))].reset_index(drop=True)
 assert xp[rows+['days','n','zeros']].equals(xp0[rows+['days','n','zeros']])
 print('prior primary SHA same',int((xp.sha256==xp0.sha256).sum()),'of',len(xp))
 pd.testing.assert_frame_equal(xp.drop(columns='sha256'),xp0.drop(columns='sha256'),atol=1e-11,rtol=1e-10)
 k=n=0;worst=0.;peak=0.;max_rule={r:0. for r in RULES}
 with gzip.open(A/'predictions.gz','rb') as gz:
  for meta,dates,sub,axes,pack,F in generate(False):
   for h in H:
    for j,r in enumerate(RULES):
     p=F[h][:,:,j]
     assert sha(p)==local.sha256[k]
     g=np.frombuffer(gz.read(p.size*8),dtype='<f8').reshape(p.shape)
     assert sha(g)==author.sha256[k]
     diff=abs(p-g);tol=1e-14+1e-10*abs(g)
     worst=max(worst,diff.max());peak=max(peak,(diff/tol).max())
     max_rule[r]=max(max_rule[r],diff.max())
     for i,b in zip(*np.where(~(diff<=tol))):
      bad=(*meta.values(),h,r,dates[i],NAMES[b],p[i,b],g[i,b])
      fail.append(bad);print('DIFF forecast',bad)
     k+=1;n+=p.size
  assert not gz.read(1)
 print('prediction',k,n,worst,peak,'errors',len(fail),max_rule)
 key=['branch','block','ticker']
 table('ledger',load(D/'ledger599.csv'),author.drop(columns='sha256'),rows)
 for label,keys in [('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',['branch','block','h','signal']),('inputs',key+['day']),('counts',key+['h','rule'])]:
  ext='.csv.gz' if label=='inputs' else '.csv'
  table(label,load(D/(label+'599'+ext)),load(A/(label+ext)),keys)
 head=['branch','block','h']
 support=load(D/'support599.csv').rename(columns={'days':'dates'})
 support['active']=support.active.astype(bool)
 model=load(D/'params599.csv')
 bfields=['b'+str(k) for k in range(17)]
 long=model.melt(id_vars=head+['rule','beta','norm'],value_vars=bfields,var_name='id',value_name='b')
 long['ticker']=long.pop('id').map(dict(zip(bfields,NAMES)))
 params=long.merge(support,on=head+['ticker'],validate='many_to_one')
 table('params',params,load(A/'params.csv'),head+['rule','ticker'])
 graph=load(D/'diag599.csv').rename(columns=dict(signal='rule',distance='edge',spread='span',norm='delta'))
 table('graph',graph,load(A/'graph.csv'),head+['rule'])
 ed=load(D/'edges599.csv').rename(columns=dict(i='left',j='right',n='common',mJ='J_both',mN='N_both',nJ='J_any',nN='N_any'))
 table('edges',ed,load(A/'edges.csv'),head+['left','right'])
 assert not fail,len(fail)
 print('PASS')
if __name__=='__main__':compare()
