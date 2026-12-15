from base617 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('dates',k+['s']),('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal']),('ledger',rows)]:
 a=load(D/(('windows' if tag=='dates' else tag)+'617.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='counts':a=a.drop(columns='active')
 if tag=='gains':a.signal+='R'
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
old=load(D/'support617.csv')
assert len(old)==48
table('support',old.drop(columns=['rows','transitions']).rename(columns={'dates':'training','active':'available','pairs':'transitions','history':'level2','second':'ok'}),load(A/'support.csv'),k)
p=load(D/'params617.csv')
t=p.merge(old,on=k,suffixes=('','_prior'),validate='one_to_one')
assert len(t)==48 and t.dates.eq(t.dates_prior).all() and t.n.eq(t.rows).all() and t.pairs.eq(t.pairs_prior).all()
w=load(D/'weights617.csv')
wt=pd.concat([w[k+[a+'m',a+'i']].rename(columns={a+'m':'market',a+'i':'personal'}).assign(rule=a) for a in RULES[5:]])
table('weights',wt,load(A/'weights.csv'),rows)
out=[]
for meta,dates,sub,axes,pack,F in generate():
 for h in H:
  y=targets(sub,dates,h)
  ok=y>0
  z=y[ok,None]/F[h][ok,1:5]
  f=F[h][ok,1:5]
  l=z-1-np.log(z)
  im=np.log(f[:,1]/f[:,0]);ii=np.log(f[:,2]/f[:,0])
  th=z[:,0]*np.expm1(-im)*np.expm1(-ii)
  err=abs(l[:,3]+l[:,0]-l[:,1]-l[:,2]-th)
  assert (np.sign(th)==np.sign(im*ii)).all()
  out.append(dict(**meta,h=h,interaction_error=err.max()))
u=p.drop(columns=['rank','n','last','last_pair']).rename(columns={'pairs':'transitions'})
y=w.iloc[:,:w.columns.get_loc('Fm')].rename(columns={'dates':'n','A':'scale','diff':'delta',**{'p'+str(i):'prob'+str(i) for i in range(4)}})
b=load(A/'params.csv')
a=u.merge(y,on=k).merge(pd.DataFrame(out),on=k)
pen=load(D/'pen617.csv').rename(columns={'rows':'exceed','private':'solo','dates':'events',**{r+l:r+str(idx) for r in 'ZCLD' for idx,l in enumerate('mi')}})
a=a.merge(pen,on=k,validate='one_to_one')
old=load(P/'early_616/params.csv')
assert old.equals(b[old.columns])
assert (abs(a.set_index(k).grad-b.set_index(k).grad)<=1e-11).all()
table('params',a,b,k)
print('absolute max gap interaction',a.interaction_error.max(),b.interaction_error.max())
for line in (A/'source.txt').read_text().splitlines()[1:]:
 f,h=line.split()
 assert hashlib.sha256((P/'early_616'/f).read_bytes()).hexdigest()==h
 assert hashlib.sha256((A/f).read_bytes()).hexdigest()==h
 print('identical',f)
a=load(P/'early_616/ledger.csv')
b=load(A/'ledger.csv')
a=a[a.rule.isin(RULES[:8])]
b=b[b.rule.isin(RULES[:8])]
assert len(a)==len(b)==432 and a.set_index(rows).sort_index().sha256.equals(b.set_index(rows).sort_index().sha256)
print('B XP M I T F P U equal')
assert not fail,len(fail)
print('PASS')
