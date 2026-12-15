from review722 import *
frozen('FREEZE722.txt')
doc=(P/'deep_722/ANALIZ.md').read_bytes();print(hashlib.sha256(doc).hexdigest())
errors=[]
def test(name,x,a,n=6):
 r=np.array(x,float)
 print(name,r.tolist(),np.round(r,n).tolist())
 if not np.array_equal(np.round(r,n),a):errors.append(name)
q=load(D/'support722.csv')
for name,n in [('AFLT',37),('IRAO',27)]:
 b=q[(q.block=='2015Q2')&(q.ticker==name)]
 assert (b.full==n).all() and (b.p1==21).all() and (b.p5==17).all()
dec=load(D/'decision722.csv')
assert dec.wins.sum()==dec.passed.sum()==0 and dec.outer.sum()==1 and dec[dec.outer][['branch','h','signal']].values.tolist()==[['full',22,'B']]
for row in doc.decode().split('```')[1].strip().splitlines()[1:]:
 yr,h,*values=row.split()
 tb=p[(p.block==yr)&(p.h==int(h))].set_index('rule')
 test((yr,h),tb.loss[['XP','AT','BT','CT']],[float(i.replace(',','.')) for i in values])
assert w.loc['T2019',5].AD<w.loc['T2019',5].AT and round(w.loc['T2019',5].AD,6)==.416090
assert dec[(dec.branch=='T2019')&(dec.h==5)&(dec.signal=='A')].names.item()==13
for yr in ('2016','2018'):
 first=yr=='2016'
 y=p[(p.block==yr)&(p.h==22)].set_index('rule')
 i=c[(c.block==yr)&(c.h==22)&(c.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 a,b,h=[i.XP-i[k] for k in ['AT','BT','CT']]
 assert (a.xs('ticker').idxmin(),a.xs('ticker').idxmax())==(('LSRG','MTLR') if first else ('MTLR','LSRG'))
 assert (b.xs('ticker')>0).sum()==(14 if first else 7) and b.xs('ticker').idxmin()=='MTLR'
 assert (b.xs('month')>0).sum()==(8 if first else 5) and (b.xs('t')*(1 if first else -1)>0).all() and (h.xs('t')>0).sum()==1
 r=d[(d.block==yr)&(d.h==22)&(d.signal=='BT')].iloc[0]
 test('split',r[['level','sorting','cost']],[.008026,-.000837,.001835] if first else [-.003781,.000478,.002203])
 r=g[(g.block==yr)&(g.h==22)&(g.signal=='BT')&(g.parent=='XP')].iloc[0]
 assert (r.up,r.false_up)==((86,61) if first else (111,80))
 bv=v[(v.block==yr)&(v.part=='T')&(v.channel=='B')];cv=v[(v.block==yr)&(v.part=='T')&(v.channel=='C')]
 assert (bv.theta>0).all()
 test('mix C',[cv.weight.min(),cv.weight.max()],[.0089,.0112] if first else [.0222,.0254],4)
 test('gain C',y.loss.XP-y.loss.CT,.000017 if first else .000001)
 assert (y.loc['BT',['rmse','mae']]<y.loc['XP',['rmse','mae']]).all()
 assert (((y.loc['AT',['rmse','mae']]-y.loc['XP',['rmse','mae']])*(1 if first else -1))<0).all()
 if first:test('day',r[['best_v','gain']],[.000177,.005354])
 else:
  test('mix B',[bv.weight.min(),bv.weight.max()],[.505,.800],3)
  test('linear',r[['linear','logpart']],[-.063380,.057874])
  assert y.loss.BG>y.loss.XP and y.loss.BP>y.loss.XP and y.rmse.CT<y.rmse.XP and y.mae.CT>y.mae.XP
  test('error',[y.rmse.XP,y.rmse.BT,y.mae.XP,y.mae.BT],[.000795158,.000794555,.000266909,.000257242],9)
assert 162670+1242==163912 and round(.1*(.1-np.log1p(.1)),5)==.00047
assert not errors,errors
print('ALL PASS')
