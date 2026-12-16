from pre820 import *
def run():
 seal('READY820.txt');seal('PREFREEZE820.txt')
 assert (D/'AUDIT820_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate820.csv').passed.all()
 ref=load(D/'support820.csv').fillna('').set_index(keys+['channel'])
 people=[];scores=[];gr=[];flags=[]
 for row,axes,s,stack,l,j,ct,a,u,c,ok in records():
  tag={k:row[k] for k in keys+['channel']}
  assert ref.loc[tuple(tag.values())].to_dict()=={k:v for k,v in row.items() if k not in tag}
  prior=stack[0][0]['L_J']
  F,y,v,_=stack[l]
  ev=y>0
  match=np.logical_and.reduce([k[1]>0 for k in stack])
  y1=stack[0][1]
  assert ev.any(0).all() and match.any(0).all()
  def direction(h):
   valid=row['days']>=22 and row['names']==17 and np.count_nonzero(a[:,h,j])>=9
   if h==l:assert valid==ok
   return u[:,:,j].T*a[:,h,j]*valid
  w1=direction(0);w=direction(l)
  both=[]
  for k,name in enumerate(NAMES):
   m=match[:,k]
   vals=terms(y1[m,k],y[m,k],prior[m,k],F['L_J'][m,k],w1[m,k],w[m,k]).mean(0)
   both.append(sum(vals))
   people.append(dict(**tag,ticker=name,train=ct[k],sign=a[k,l,j],clip=c[k,j],n=ev[:,k].sum(),m=m.sum(),base=vals[0],future=vals[1],anchor=vals[2],residual=vals[3],distance=abs(np.log(F['L_J'][m,k]/prior[m,k])).mean()))
  passed=bool(row['active'])
  for scope,mask in [('all',ev),('matched',match)]:
   for rule,F0 in F.items():
    rho=np.where(mask,y/F0,1.)
    z=w*(rho-1);n=mask.sum(0);p=z.sum(0)/n
    score=fsum(p)/17;curvature=fsum(((w*w*rho*mask).sum(0)/n))/17
    pos=int(sum(p>1e-12))
    weighted=z/(17*n)
    peak,floor=daily(v[mask],weighted[mask])
    scores.append(dict(**tag,scope=scope,rule=rule,n=mask.sum(),score=score,curvature=curvature,positive=pos,peak=peak,floor=floor))
    if rule!='L_J':continue
    passed&=score-max(0.,peak)>1e-12 and pos>=9
    if scope=='matched':
     np.testing.assert_allclose(p,both,atol=1.e-12,rtol=0.)
    elif 'Q' not in tag['block']:
     if not l and not j:
      t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
     for axis,group in [('month',np.broadcast_to(s.astype('datetime64[M]').astype(str)[:,None],y.shape)),('t',t)]:
      check=[]
      for key in np.unique(group[mask]):
       keep=mask&(group==key)
       value=fsum(weighted[keep]);check.append(value)
       gr.append(dict(**tag,axis=axis,key=str(key),n=keep.sum(),score=value))
      assert abs(fsum(check)-score)<1e-12
  flags.append(dict(**tag,pass0=int(passed)))
 g=gates(flags,'pass0')
 assert (len(people),len(scores),len(g))==(2754,1620,18)
 for name,rows in [('personal',people),('scores',scores),('groups',gr),('decision',g)]:output(name,rows)
 print('PASS')
if __name__=='__main__':run()
