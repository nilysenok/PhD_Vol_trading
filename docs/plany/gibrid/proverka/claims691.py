from review691 import *
from hashlib import sha256
print(sha256((D.parent/'deep_691/ANALIZ.md').read_bytes()).hexdigest())
eq=np.testing.assert_equal
z=e[e.block=='2018'].set_index('segment').loc[['2015','2016','2017','all']]
print(z.to_string(float_format='%.10f'))
eq(z[['L','N','E','R']].to_numpy().round(5),[[.07106,.05047,.69748,.80587],[.07179,.05325,.89560,.97611],[.05615,.04581,1.11068,1.19835],[.06611,.04981,.91085,1.00227]])
eq((100*z.commonE.to_numpy()).round(2),[25.91,24.31,16.39,21.31])
eq(z.loc['all',['LN','LE','NE']].to_numpy(float).round(5),[-.00225,-.01687,-.00538])
b=q[(q.segment=='all')&(~q.block.str.contains('Q'))]
eq(b[['cos','lo','hi']].to_numpy().round(5),[[.41576,.30640,.43661],[-.03819,-.04627,-.03052],[.06942,.06544,.10245],[.35252,.32417,.36765],[-.01964,-.02312,-.01712],[.02261,.01972,.02777]])
assert round(100*b.peak.iloc[0],2)==51.27 and round(100*b.pos.iloc[4],2)==54.58
for ch,y,x in [('S','2016','MTLR'),('S','2018','MTLR'),('A','2018','OGKB')]:
 c=p[(p.segment=='all')&(p.ticker!='all')&(p.block==y)&(p.channel==ch)].set_index('ticker').cos
 print(ch,y,c.idxmin(),c.idxmax())
 assert c.idxmin()==x
 if ch=='A':assert c.idxmax()=='MOEX'
eq(q[(q.channel=='A')&(q.segment=='2016')][['cos','hi']].to_numpy().round(5),[[-.01708,-.01105]])
eq(q[(q.channel=='A')&(q.segment=='2017')].cos.to_numpy().round(5),[.02518])
assert q[(q.channel=='V')&(q.segment=='2017')].lo.iloc[0]>0
eq(get('support').complete.to_numpy(),pd.read_csv(D/'support687.csv').complete.to_numpy())
assert '5 passed' in (D.parent/'deep_691/tests_691.txt').read_text()
print('PASS')
