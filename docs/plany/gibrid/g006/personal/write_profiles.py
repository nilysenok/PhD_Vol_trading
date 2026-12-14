"""Render already computed early profiles; no source or fitting access."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent
P=pd.read_csv(ROOT/'PROFILE.csv',float_precision='round_trip').set_index(['block','ticker','field'])
T=pd.read_csv(ROOT/'TASK_SUPPORT.csv').set_index(['block','ticker','h'])
C=pd.read_csv(ROOT/'COVERAGE.csv').set_index(['block','ticker'])
NAMES=pd.read_csv(ROOT/'TICKERS.csv').ticker.tolist()
FIELDS=[('RV median','rv_median'),('phi AR1','ar1_phi'),('half-life','ar1_half_life'),('ACF22','logrv_acf22'),('ACF63','logrv_acf63'),('beta market','market_logrv_beta'),('p(J>0)','jump_frequency_positive'),('p(J>=RV/2)','jump_frequency_half'),('HHI turnover','turnover_hhi_median'),('negative RV','rsvneg_mean_share')]
def val(x):return 'n/a' if pd.isna(x) else f'{x:.4g}'
def write():
 folder=ROOT/'profiles';folder.mkdir(exist_ok=True)
 for ticker in NAMES:
  lines=[f'# {ticker}: ранний научный профиль','', 'Только A=2014–15, B=2016, C=2014–17, D=2018.', 'Прогноза и выбранного персонального правила нет.','', '```','Показатель            A         B         C         D']
  for label,field in FIELDS:lines.append(f'{label:<13}'+''.join(' '+f'{val(P.loc[(b,ticker,field),"estimate"]):>9}' for b in 'ABCD'))
  lines+=['```','','RV — исходная дневная дисперсия; phi/ACF/beta и доли безразмерны.','half-life — эквивалент AR1 в сессиях, не физический срок эффекта.','','Интервалы D, описательный bootstrap:','']
  for label,field in [('phi','ar1_phi'),('beta','market_logrv_beta'),('ACF63','logrv_acf63')]:
   r=P.loc[('D',ticker,field)];lines.append(f'- {label}: {val(r.estimate)}, n={int(r.n)}, 95% [{val(r.ci_low)}, {val(r.ci_high)}], boot={int(r.bootstrap_defined)}/499.')
  lines+=['','```','Блок  Исходная ось  Зрелые h1   h5  h22']
  for b in 'ABCD':lines.append(f'{b:>4} {int(T.loc[(b,ticker,1),"n_axis"]):>13} {int(T.loc[(b,ticker,1),"n_mature"]):>10} {int(T.loc[(b,ticker,5),"n_mature"]):>4} {int(T.loc[(b,ticker,22),"n_mature"]):>4}')
  lines+=['```','',f'В D пригодных баровых дней: {int(C.loc[("D",ticker),"valid24_days"])}; наблюдавшихся: {int(C.loc[("D",ticker),"bar_dates"])}.','', 'Сектор, FX/сырьё, события и ранние OOS-компоненты не оценены:','см. [ограничения](../KNOWN_BLOCKERS.md) и UNAVAILABLE.csv.','Все 26 полей, n/пропуски/интервалы — [PROFILE.csv](../PROFILE.csv).','Профиль 2018 нельзя использовать для выбора правила full до 2017.']
  for block in '\n'.join(lines).split('```')[1::2]:assert all(len(x)<=60 for x in block.splitlines())
  (folder/(ticker+'.md')).write_text('\n'.join(lines)+'\n')
 (ROOT/'PAPERS.md').write_text('# Ранние профили всех 17 бумаг\n\nТолько отображение уже проверенных P000; не набор выбранных правил.\n\n'+'\n'.join(f'- [{t}](profiles/{t}.md)' for t in NAMES)+'\n')
 print('Rendered all17 early profiles from existing output; no new estimates')
if __name__=='__main__':write()
