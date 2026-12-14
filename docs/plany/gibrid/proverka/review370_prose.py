"""Check only already published review370 arithmetic and channel wording."""
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def audit():
 p=pd.read_csv(ROOT/'review_370/SUMMARY.csv')
 for h,share,scale in [(1,78.36,.221309),(5,70.28,.310233),(22,66.02,.359357)]:
  g=p.loc[p.h.eq(h)];assert len(g)==3
  assert round(float((g.within_tp/g.qlike).mean()*100),2)==share
  assert round(float(g.within_ticker.min()),6)==scale
  print('PASS prose',h,'within-date share and ideal paper-scale residual')
 h22=p.loc[p.h.eq(22)]
 assert round(float((h22.qlike-h22.single).min()),6)==.327403
 for n in (369,370):
  c=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv');g=c.loc[c.h.eq(22)].set_index('channel')
  np.testing.assert_array_equal(g.loc[['x2','x3'],'mean_x'],[0.,0.])
  assert g.loc['x1','mean_x']>0
 c=pd.read_csv(ROOT/'deep_370/CHANNELS.csv').set_index(['h','channel'])
 assert round(float(c.loc[(22,'x1'),'mean_abs']),6)==.000012
 print('PASS h22 isolated-large-error residual and existing confirmation-channel text')
 print('No forecasts or new evaluation metrics calculated; literature claims not checked')


if __name__=='__main__':audit()
