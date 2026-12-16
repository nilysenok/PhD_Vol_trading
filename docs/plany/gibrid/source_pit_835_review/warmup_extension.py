"""Independent source-only extension on July S01 origin dates."""
import csv,hashlib,json
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
import numpy as np
from docs.plany.gibrid.source_pit_835_review.check import SRC,OUT,inspect


def main():
    from models_v2.gl3v.gibrid.screen591 import source
    # Only the origin-date field is used; no labels, losses, ratios or readiness.
    raw=source('2016-12-31')
    s=np.unique(raw.date.to_numpy('datetime64[D]'))
    days=s[(s>=np.datetime64('2014-07-11'))&(s<=np.datetime64('2014-07-31'))]
    assert len(days)>0
    cdx={r[0]:r for r in json.loads((SRC/'cdx_0.txt').read_text())[1:]}
    states=[]
    for m in json.loads((SRC/'versions.json').read_text()):
        mapped={**m,'body_sha1':m['sha1'],'cdx_sha1':cdx[m['capture_utc']][-1]}
        r,t=inspect((SRC/m['file']).read_bytes(),mapped,cdx[m['capture_utc']])
        cap=datetime.strptime(m['capture_utc'],'%Y%m%d%H%M%S').replace(tzinfo=timezone.utc)
        last=max(day for day,value in t.items() if value is not None)
        states.append((cap.astimezone(ZoneInfo('Europe/Moscow')).date(),m['capture_utc'],last,t[last],m['sha256']))
    rows=[]
    for day in days:
        origin=datetime.fromisoformat(str(day)).date()
        available=[v for v in states if v[0]<origin]
        assert available
        local,stamp,last,level,sha=available[-1]
        rows.append(dict(origin=str(origin),known=1,capture_utc=stamp,capture_local_date=str(local),
                         last_row=str(last),level=level,row_age_days=(origin-last).days,sha256=sha))
    # The existing warmup export is checked as an independent comparison only.
    exported=list(csv.DictReader((SRC.parent/'warm_836/availability.csv').open()))
    touched=0
    keyed={r['origin']:r for r in rows}
    for row in exported:
        if row['origin'] not in keyed:continue
        reference=keyed[row['origin']]
        for field in reference:
            if field in ('known','level','row_age_days'):assert float(row[field])==reference[field]
            else:assert row[field]==reference[field]
        touched+=1
    assert touched==len(days)*17
    with (OUT/'SOURCE_EXTENSION_WARMUP.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    report=dict(status='SOURCE_EXTENSION_WARMUP_PASS',origins=len(days),per_name_rows_checked=touched,
                first=str(days[0]),last=str(days[-1]),known=len(days),
                unique_captures=sorted({r['capture_utc'] for r in rows}),
                allowed_fields=['last_captured_positive_VVIX_percent','row_age_calendar_days'],
                original_contract_unchanged=True,model_ready_not_checked=True,
                original_verdict_sha256=hashlib.sha256((OUT/'NARROW_VERDICT.md').read_bytes()).hexdigest(),
                original_contract_sha256=hashlib.sha256((SRC/'SOURCE_CONTRACT.md').read_bytes()).hexdigest())
    (OUT/'SOURCE_EXTENSION_WARMUP.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))

if __name__=='__main__':main()
