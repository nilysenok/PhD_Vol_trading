"""Only arithmetic of registered report and review500 descriptions."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def audit():
 text=(ROOT/'OTCHET_krugi_498_500.md').read_text();review=(ROOT/'review_500/RAZBOR.md').read_text();p=pd.read_csv(ROOT/'review_500/SUMMARY.csv')
 for h,share,level,single in [(1,78.92,.220462,.183241),(5,70.55,.311962,.279519),(22,58.43,.390724,.377981)]:
  g=p.loc[p.h.eq(h)];assert len(g)==3
  assert round(float((g.within_tp/g.qlike).mean()*100),2)==share;assert round(float(g.within_ticker.min()),6)==level;assert round(float((g.qlike-g.single).min()),6)==single
  for value,digits in [(share,2),(level,6),(single,6)]:assert f'{value:.{digits}f}'.replace('.',',') in review
 def value(n):
  q=pd.read_csv(ROOT/f'krug_{n}/REZ.csv').set_index(['period','h','pravilo']);return float(q.loc[('T2019',22,f'H{n}_P22'),'m17'])
 assert f'{value(498)-value(499):.5f}'.replace('.',',') in text
 assert f'{value(499)-value(500):.5f}'.replace('.',',') in text
 joint=pd.read_csv(ROOT/'deep_500/JOINT.csv').set_index(['k','period','h']);t=joint.loc[(22,'T2019',22)];full=joint.loc[(22,'full',22)]
 assert min(t.c12,t.c13,t.c23)>.9995;assert int(t.any_win)==1571 and int(t.all_win)==1511
 for row in (t,full):assert f'{row.oracle:.6f}'.replace('.',',') in text
 groups=pd.read_csv(ROOT/'deep_500/GROUPS.csv',dtype={'key':str});years=groups.loc[groups.rule.eq('H500_P22')&groups.period.eq('full')&groups.h.eq(22)&groups.axis.eq('year')];assert len(years)==9 and years.dq.ge(0).all()
 baseline=pd.read_csv(ROOT/'krug_152/REZ.csv').set_index(['period','h','pravilo']);assert value(500)>baseline.loc[('T2019',22,'H152_P22'),'m17']
 for block in __import__('re').findall(r'```(.*?)```',text,__import__('re').S):
  for line in block.splitlines():assert len(line)<=60,(len(line),line)
 print('PASS review500 shares/minima and h22 interpretation; report registered gains, correlations,1571/1511,oracles;tables<=60;no additional cuts or forecasts')
if __name__=='__main__':audit()
