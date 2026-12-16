import csv,datetime as dt,json,sys
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent;MOS=ZoneInfo('Europe/Moscow')
manifest=json.loads((R/'manifest.json').read_text());previous=None;revisions=[];bodies=[]
for m in manifest:
 rows=list(csv.reader((R/m['file']).read_text().splitlines()))
 assert 'CBOE S&P 500 3-Month Volatility Index (VXV)' in rows[1][0]
 assert [v.strip().upper() for v in rows[2]]==['','OPEN','HIGH','LOW','CLOSE']
 values={};missing=[]
 for row in rows[3:]:
  if not row or not row[0].strip():continue
  date=dt.datetime.strptime(row[0].strip(),'%m/%d/%Y').date().isoformat()
  assert date not in values
  if not row[4].strip():missing.append(date);continue
  val=float(row[4]);assert np.isfinite(val) and val>0
  values[date]=val
 if previous is not None:
  common=previous.keys()&values.keys();changed=[d for d in common if previous[d]!=values[d]]
  revisions.append(dict(capture_utc=m['capture_utc'],common=len(common),changed=len(changed),max_abs=max([abs(previous[d]-values[d]) for d in changed],default=0)))
 previous=values
 c=dt.datetime.strptime(m['capture_utc'],'%Y%m%d%H%M%S').replace(tzinfo=dt.timezone.utc)
 last=max(values);assert dt.date.fromisoformat(last)<=c.date()
 bodies.append(dict(capture_utc=m['capture_utc'],capture_local_date=c.astimezone(MOS).date().isoformat(),rows=len(values),missing_dates=missing,first=min(values),last=last,level=values[last]))
records=[]
for tag,yr in [('full',2016),('T2019',2018)]:
 with np.load(R.parent/'early_830'/f'prefix_{tag}.npz',allow_pickle=False) as d:origins=d['s']
 for value in origins:
  origin=dt.date.fromisoformat(str(value));eligible=[m for m in bodies if m['capture_local_date']<origin.isoformat()];m=eligible[-1] if eligible else None
  records.append(dict(branch=tag,origin=origin.isoformat(),block=str(yr) if origin.year==yr else str(pd.Period(origin,freq='Q')),capture_utc=m['capture_utc'] if m else '',known=int(m is not None),last_row=m['last'] if m else '',level=m['level'] if m else np.nan,row_age_days=(origin-dt.date.fromisoformat(m['last'])).days if m else np.nan))
a=pd.DataFrame(records)
summary=a.groupby(['branch','block']).agg(origins=('origin','size'),known=('known','sum'),unique_captures=('capture_utc','nunique'),min_age=('row_age_days','min'),median_age=('row_age_days','median'),max_age=('row_age_days','max')).reset_index()
if '--check' in sys.argv:
 assert bodies==json.loads((R/'bodies.json').read_text());assert revisions==json.loads((R/'revisions.json').read_text())
 pd.testing.assert_frame_equal(pd.read_csv(R/'origins.csv',dtype={'capture_utc':str}),a,check_dtype=False)
 pd.testing.assert_frame_equal(pd.read_csv(R/'coverage.csv'),summary,check_dtype=False)
else:
 (R/'bodies.json').write_text(json.dumps(bodies,indent=2)+'\n');(R/'revisions.json').write_text(json.dumps(revisions,indent=2)+'\n');a.to_csv(R/'origins.csv',index=False);summary.to_csv(R/'coverage.csv',index=False)
print(summary.to_string(index=False));print('PASS: seven vintage CSV and strict-date real-origin coverage')
