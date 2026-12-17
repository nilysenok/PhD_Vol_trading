"""Calendar/receipt metadata checks on artificial records only."""
from datetime import date,datetime,timedelta
from hashlib import sha256
import json
from .calendar import calendar,schedule,native_origin_known,MOSCOW


def main():
    names=tuple(f'SYNTHETIC_{i:02d}' for i in range(17))
    digest=sha256(json.dumps(names,separators=(',',':')).encode()).hexdigest()
    counts={}
    for branch in ('full','T2019'):
        queries=list(calendar(branch,names,digest));counts[branch]=len(queries)
        assert len(queries)==len(set(queries)) and all(q[1].hour==9 and q[1].tzinfo==MOSCOW for q in queries)
        assert all(q[3] in (1,5,22) for q in queries)
        assert len(schedule(branch))==14
        outer=[e for e in schedule(branch) if e[2]=='outer']
        assert all(e[0].month==e[0].day==1 for e in outer)
    assert counts==dict(full=204918,T2019=93126)
    cut=datetime(2017,1,1,tzinfo=MOSCOW);origin=date(2016,12,29)
    receipts={(origin,names[0]):(cut-timedelta(seconds=1),'a'*64)}
    assert native_origin_known(origin,names[0],cut,receipts)
    assert not native_origin_known(origin,names[1],cut,receipts)
    receipts[origin,names[0]]=(cut,'a'*64)
    assert not native_origin_known(origin,names[0],cut,receipts)
    assert list(calendar('full',names,digest))==list(calendar('full',names,digest))
    print('PASS pure production metadata: fixedcivil09MSK17x3/annualJanY/positive-origin-only; no data/model reads')


if __name__=='__main__':main()
