import datetime as dt,json,csv,sys
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np,pandas as pd
from versions import parse
R=Path(__file__).resolve().parent
MOS=ZoneInfo('Europe/Moscow')
versions=json.loads((R/'versions.json').read_text())
for v in versions:
 v['local']=dt.datetime.strptime(v['capture_utc'],'%Y%m%d%H%M%S').replace(tzinfo=dt.timezone.utc).astimezone(MOS).date()
 values,_,_=parse((R/v['file']).read_bytes());v['level']=values[v['last']]
rows=[]
for tag,yr in [('full',2016),('T2019',2018)]:
 with np.load(R.parent/'early_830'/f'prefix_{tag}.npz',allow_pickle=False) as d:origins=d['s']
 for value in origins:
  origin=dt.date.fromisoformat(str(value));eligible=[v for v in versions if v['local']<origin];v=eligible[-1] if eligible else None
  rows.append(dict(branch=tag,origin=origin.isoformat(),block=str(yr) if origin.year==yr else str(pd.Period(origin,freq='Q')),capture_utc=v['capture_utc'] if v else '',capture_local_date=v['local'].isoformat() if v else '',last_row=v['last'] if v else '',known=int(v is not None),level=v['level'] if v else np.nan,capture_age_days=(origin-v['local']).days if v else np.nan,row_age_days=(origin-dt.date.fromisoformat(v['last'])).days if v else np.nan))
a=pd.DataFrame(rows)
summary=a.groupby(['branch','block']).agg(origins=('origin','size'),known=('known','sum'),unique_captures=('capture_utc','nunique'),min_row_age=('row_age_days','min'),median_row_age=('row_age_days','median'),max_row_age=('row_age_days','max')).reset_index()
if '--check' in sys.argv:
 pd.testing.assert_frame_equal(pd.read_csv(R/'real_origins.csv',dtype={'capture_utc':str}),a,check_dtype=False)
 pd.testing.assert_frame_equal(pd.read_csv(R/'real_coverage.csv'),summary,check_dtype=False)
else:a.to_csv(R/'real_origins.csv',index=False);summary.to_csv(R/'real_coverage.csv',index=False)
# Same-day and historical offset assertions independent of market outcomes.
assert dt.datetime(2014,7,30,5,tzinfo=dt.timezone.utc).astimezone(MOS).utcoffset()==dt.timedelta(hours=4)
assert dt.datetime(2018,1,1,tzinfo=dt.timezone.utc).astimezone(MOS).utcoffset()==dt.timedelta(hours=3)
assert all(dt.date.fromisoformat(r['capture_local_date'])<dt.date.fromisoformat(r['origin']) for r in rows if r['known'])
print(summary.to_string(index=False))
