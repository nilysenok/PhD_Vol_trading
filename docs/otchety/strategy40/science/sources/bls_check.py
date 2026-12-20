"""Cross-check only dated archive extracts. Offline. Never infer an execution time."""
from collections import Counter
import csv
from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import sys
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
CAL='f20d4e5352758203f3658740ec34a55d359b74290ae38ca4f5bbb6a147932f7c'
FACTS='f66815e4aaba43d8777cec6aeb53ac93f7c4c0477d349ba3de34849020794723'


def check(ok,key):
    if not ok:
        raise ValueError(key)


def read(path,pin):
    raw=(HERE/path).read_bytes()
    check(sha256(raw).hexdigest()==pin,path)
    return list(csv.DictReader(io.StringIO(raw.decode())))


def verify(c,f):
    check(len(c)==len(f)==84,'coverage')
    clock=Counter()
    weekday=Counter()
    updated=[]
    affected=[]
    gaps=[]
    revised=Counter()
    ids=set()
    for i,(r,a) in enumerate(zip(c,f)):
        d=date.fromisoformat(r['day'])
        check(a['day']==r['day'] and (d.year,d.month)==(2015+i//12,1+i%12),'day')
        ref=d.replace(day=1)-timedelta(days=1)
        check(r['ref_month']==ref.strftime('%Y-%m'),'month')
        check(r['archive']==d.strftime('https://www.bls.gov/news.release/archives/empsit_%m%d%Y.htm')
              and r['calendar']==d.strftime('https://www.bls.gov/schedule/%Y/home.htm'),'link')
        check(a['release_id'] not in ids and re.fullmatch('USDL-'+d.strftime('%y')+'-[0-9]{4}',
              a['release_id']),'USDL')
        ids.add(a['release_id'])
        check(a['embargo_et']==r['hour_new_york']=='08:30','clock')
        usa=datetime.combine(d,time(8,30),ZoneInfo('America/New_York'))
        msk=usa.astimezone(ZoneInfo('Europe/Moscow'))
        check(msk.date()==d and msk.hour in (15,16) and msk.minute==30,'timezone')
        clock[msk.strftime('%H:%M')]+=1
        weekday[d.weekday()]+=1
        check(int(a['summary_k'])==int(a['change_k'])==
              int(a['current_level_k'])-int(a['prior_level_k']),'nonfarm total')
        check(a['changed_payroll'] in ('0','1') and a['reissue'] in ('0','1'),'flag')
        if a['reissue']=='1':
            updated.append(str(d))
        if a['changed_payroll']=='1':
            affected.append(str(d))
        if i:
            check(f[i-1]['announcement_for_next']==a['day'],'previous notice')
            gaps.append((d-date.fromisoformat(f[i-1]['day'])).days)
            changed=int(a['prior_revised_k'])!=int(f[i-1]['change_k'])
            revised['different' if changed else 'same']+=1
        if i==83:
            check(not a['announcement_for_next'],'outside end')
    return dict(count=len(f),previous=len(gaps),minimum=min(gaps),maximum=max(gaps),
                weekdays={str(k):v for k,v in weekday.items()},moscow=dict(clock),
                reissues=updated,affected=affected,next_version=dict(revised))


def main(commit=False):
    p=HERE/'bls01.jsonl'
    events=list(map(json.loads,p.read_bytes().splitlines()))
    check([x['event'] for x in events]==(['START','EXTRACT'] if commit else ['START','EXTRACT','PASS']),'chain')
    check(events[0]['pins']['bls_calendar.csv']==CAL and events[1]['sha']==FACTS and
          sha256((HERE/'US_RELEASES.md').read_bytes()).hexdigest()==events[0]['pins']['US_RELEASES.md'],'inputs')
    report=verify(read('bls_calendar.csv',CAL),read('bls_facts.csv',FACTS))
    code=sha256(Path(__file__).read_bytes()).hexdigest()
    if commit:
        with p.open('a') as out:
            print(json.dumps(dict(event='PASS',utc=datetime.now(timezone.utc).isoformat(),
                                  calls=0,stats=report,code=code),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
    else:
        check(report==events[-1]['stats'] and events[-1]['code']==code,'summary')
    print(report)


if __name__=='__main__':
    check(sys.argv[1:] in ([],['complete']),'arguments')
    main(bool(sys.argv[1:]))
