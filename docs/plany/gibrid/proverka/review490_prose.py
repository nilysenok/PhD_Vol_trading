"""Only arithmetic and existing descriptions registered in review490/report491."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def audit():
 p=pd.read_csv(ROOT/'review_490/SUMMARY.csv');text=(ROOT/'review_490/RAZBOR.md').read_text();report=(ROOT/'OTCHET_krugi_489_491.md').read_text()
 for h,share,level,single in [(1,78.34,.221367,.187634),(5,70.28,.310261,.283645),(22,66.01,.359362,.327408)]:
  g=p.loc[p.h.eq(h)];assert len(g)==3
  assert round(float((g.within_tp/g.qlike).mean()*100),2)==share
  assert round(float(g.within_ticker.min()),6)==level
  assert round(float((g.qlike-g.single).min()),6)==single
  for value,digits in [(share,2),(level,6),(single,6)]:assert f'{value:.{digits}f}'.replace('.',',') in text
  if h==22:assert level>.310 and single>.310 and round(share)==66 and 'около 66%' in report
 months=pd.read_csv(ROOT/'deep_489/GROUPS.csv');months=months.loc[months.rule.eq('H489_P22')&months.period.eq('T2019')&months.h.eq(22)&months.axis.eq('month')]
 assert months.loc[months.dq.idxmin(),'key']=='2019-12'
 print('PASS review490 registered shares/minima, h22 goals not met, December489 and report ~66%; no extra cuts or forecasts')
if __name__=='__main__':audit()
