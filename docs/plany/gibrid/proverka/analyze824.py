"""Descriptive diagnostics only; never chooses a forecasting rule."""
from pathlib import Path
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
P=D.parent/'deep_824'
def run():
 ledger=pd.read_csv(D/'ledger824.csv')
 days=pd.read_csv(D/'days824.csv')
 groups=pd.read_csv(D/'groups824.csv')
 counts=pd.read_csv(D/'counts824.csv')
 dec=pd.read_csv(D/'decision824.csv')
 rows=[]
 for (br,h,rule),a in days.groupby(['branch','h','rule']):
  x=a.base.to_numpy();gain=x.sum();positive=x[x>0].sum()
  top=np.sort(x)[-min(5,len(x)):].sum()
  rows.append(dict(branch=br,h=h,rule=rule,gain=gain,positive_days=int((x>0).sum()),days=len(x),top_day=float(x.max()),gain_without_best_day=gain-x.max(),gain_without_best5=gain-top,top_positive_share=x.max()/positive if positive else np.nan))
 concentration=pd.DataFrame(rows)
 comp=[]
 for (br,block,h),a in ledger.groupby(['branch','block','h'],sort=False):
  a=a.set_index('rule')
  for rule in ['Q','X','S']:
   for ref in ['L_J','R','Q']:
    if rule==ref:continue
    comp.append(dict(branch=br,block=block,h=h,rule=rule,control=ref,dqlike=a.loss[ref]-a.loss[rule],drmse=a.rmse[ref]-a.rmse[rule],dmae=a.mae[ref]-a.mae[rule]))
 P.mkdir(exist_ok=True)
 concentration.to_csv(P/'concentration.csv',index=False)
 pd.DataFrame(comp).to_csv(P/'comparisons.csv',index=False)
 names=[]
 for (br,block,h,axis),a in groups.groupby(['branch','block','h','axis']):
  q=a.pivot(index='key',columns='rule',values='dq')
  for rule in ['Q','X','S']:
   for ref in ['L_J','R','Q']:
    if rule==ref:continue
    d=q[ref]-q[rule]
    for key,v in d.items():names.append(dict(branch=br,block=block,h=h,axis=axis,key=key,rule=rule,control=ref,gain=v))
 pd.DataFrame(names).to_csv(P/'attribution.csv',index=False)
 out=['# Круг 824: описательный разбор','',
 'Только ранние блоки 2016 и 2018; имена branch — исторические ярлыки маршрута, не новые оценки full/2019.',
 'Положительная разность означает улучшение. Исключение лучших дней — диагностика, не новая процедура.',
 '', '## Решения по заранее заданному критерию','',dec.to_string(index=False),
 '', '## Концентрация выигрыша к L_J','',concentration.to_string(index=False),
 '', '## Размер вмешательства до маски исходов','',counts.to_string(index=False),
 '', 'Числа требуют сверки с основной реализацией. Основная модель не меняется.']
 (P/'ANALIZ_CODEX.md').write_text('\n'.join(out)+'\n')
 assert len(ledger)==540 and len(dec)==18 and len(counts)==18
 assert len(concentration)==18
 print('PASS descriptive analysis; no selection')
if __name__=='__main__':run()
