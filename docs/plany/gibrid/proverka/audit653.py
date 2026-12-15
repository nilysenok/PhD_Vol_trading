from score653 import *
def get(tag):return load(D/(tag+'653.csv'+('.gz' if tag in ['graph','params'] else '')))
p=get('params');g=get('graph');cal=get('opened')
s=cal[cal.j.notna()].copy()
s['j_lag']=(pd.to_datetime(s.s)-pd.to_datetime(s.j)).dt.days
s['last_lag']=(pd.to_datetime(s.s)-pd.to_datetime(s.latest)).dt.days
for key,t in s.groupby(['branch','block']):
 print(*key,len(t),t.j.nunique(),t.j_lag.min(),t.j_lag.max(),t.last_lag.max(),t.degenerate.sum())
 assert (t.j<t.latest).all() and (t.latest<t.s).all()
 assert t.j.min()>=cal[(cal.branch==key[0])&(cal.block==key[1])].s.min()
print('all',len(cal),len(s),len(s.drop_duplicates(['branch','block','j'])),s.degenerate.sum())
assert len(g)==len(s)*17*3
assert (g.v<g.s).all()
z=g.groupby(['branch','block','h','s'])
for key in ['current','prior','b','q']:
 x=z[key].sum()
 print(key,abs(x-{'current':1.,'prior':1.,'b':0.,'q':17.}[key]).max())
 assert abs(x-{'current':1.,'prior':1.,'b':0.,'q':17.}[key]).max()<1.e-10
for key in ['v','q','b','F1','F22']:
 assert (g.groupby(['branch','block','s','ticker'])[key].nunique()==1).all()
for col in ['scale','theta','center']:
 assert (p.groupby(['branch','block','h','rule'])[[col+str(i) for i in range(4)]].nunique()==1).all().all()
print('max kkt',p.kkt.max(),'capped',p.capped.sum())
print('PASS')
