from score611 import *
for meta,dates,raw,axes,pack,F in generate():
 if meta['block']!='2018':continue
 tab=load(D/'freeze611.csv')
 z=F[22]
 def issued(k):
  q=z[:,:,RULES.index(k)]
  assert sha(q)==tab[(tab.block=='2018')&(tab.h==22)&(tab.rule==k)].sha256.item()
  return q
 a,b,*_=gains(targets(raw,dates,22),issued('XP'),issued('VR'))
 day=(a+b).sum(axis=1)
 mask=dates.astype('datetime64[M]')==np.datetime64('2018-03')
 print(dates[day.argmax()],day.max(),day[mask].min(),day[mask].max(),day[mask].sum())
 assert day[mask].min()<0<day[mask].max() and round(day[mask].sum(),6)==.000201
 print('PASS')
