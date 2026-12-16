"""Full-source as-of coverage on existing permissible origin clocks, no outcomes."""
import datetime as dt,json
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent;W=R/'weekly';MOS=ZoneInfo('Europe/Moscow')

def main():
 audit=json.loads((W/'audit.json').read_text());assert audit['complete'] and audit['responses']==626
 a=pd.read_csv(W/'snapshots.csv',dtype={'vintage_date':str,'earliest_moscow_origin':str,'last_observation':str})
 rows=[]
 for tag,yr in [('full',2016),('T2019',2018)]:
  with np.load(R.parent/'early_830'/f'prefix_{tag}.npz',allow_pickle=False) as d:origins=d['s']
  for value in origins:
   day=dt.date.fromisoformat(str(value))
   for series in ('NFCI','ANFCI'):
    eligible=a[(a.series==series)&(a.earliest_moscow_origin<=day.isoformat())].sort_values('vintage_date')
    found=not eligible.empty;r=eligible.iloc[-1] if found else None
    known=found and pd.notna(r.last_value)
    rows.append(dict(branch=tag,origin=day.isoformat(),block=str(yr) if day.year==yr else str(pd.Period(day,freq='Q')),series=series,vintage_date=r.vintage_date if found else '',observation_date=r.last_observation if found else '',known=int(known),value=float(r.last_value) if known else np.nan,observation_age_days=(day-dt.date.fromisoformat(r.last_observation)).days if found and pd.notna(r.last_observation) else np.nan,vintage_age_days=(day-dt.date.fromisoformat(r.vintage_date)).days if found else np.nan))
 result=pd.DataFrame(rows)
 summary=result.groupby(['branch','block','series']).agg(origins=('origin','size'),known=('known','sum'),vintages=('vintage_date','nunique'),min_age=('observation_age_days','min'),median_age=('observation_age_days','median'),max_age=('observation_age_days','max')).reset_index()
 result.to_csv(W/'origin_states.csv',index=False);summary.to_csv(W/'origin_coverage.csv',index=False)
 # Verify strict Moscow-date gate against conservative complete-day upper bound.
 for row in rows:
  if row['vintage_date']:
   day=dt.date.fromisoformat(row['vintage_date']);upper=dt.datetime.combine(day+dt.timedelta(days=1),dt.time(12),tzinfo=dt.timezone.utc)
   assert upper.astimezone(MOS).date()<dt.date.fromisoformat(row['origin'])
 print(summary.to_string(index=False));print('PASS: full-source strict-clock coverage; model admission remains separate')
if __name__=='__main__':main()
