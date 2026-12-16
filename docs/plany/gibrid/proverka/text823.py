from run823 import *
a=load(D/'personal823.csv');a=a[a.active==1]
b=load(D/'support823.csv');b=b[b.active==1]
assert (a.changed==0).all() and (a.pair==a.same).all() and (a.pair==a.rows).all()
for j in 'KGE':assert (a['P'+j]==a['V'+j]).all()
print(len(a),len(b))
print(a[['ratio','effQ','effX','cQ','cX','Q','X']].describe())
print(b[['ratio','V','Q','X']].describe())
for (year,h),p in a[~a.block.str.contains('Q')].groupby(['block','h']):
 print(year,h)
 for c in ['ratio','cQ','cX','effQ','effX','sQ','sX']:
  z=p.set_index('ticker')[c]
  print(c,z.idxmin(),z.min(),z.median(),z.idxmax(),z.max(),sum(z<0),sum(z<.5),sum(z>.99))
 print('angles',[(c,np.degrees(np.arccos(p[c])).median()) for c in ['cQ','cX']])
print(a[(a.Q==0)|(a.X==0)].to_string(index=False))
for name in ['RUN','RECHECK']:
 for line in (P/'deep_823'/(name+'.txt')).read_text().splitlines()[-3:]:
  file,count,h=line.split()
  buf=(P/'early_823'/(file+'.csv')).read_bytes()
  assert int(count)==len(buf.splitlines())-1 and hashlib.sha256(buf).hexdigest()==h
 print(name,'PASS')
