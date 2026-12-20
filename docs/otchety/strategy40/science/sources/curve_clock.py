"""One signed file, first visible two calendar dates later. No raw returns."""
from bisect import bisect_right
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
import json

from curve_range import parse, FIRST, LAST, need

HERE=Path(__file__).resolve().parent
RAW=HERE.parents[4]/'data/run/strategy40/sources'
LOG='5fc10ce4b3b796e47453dda3f7f4b3d39145366f6c7489ee5e3d4e07d161b4d0'
PIN='76b6f27ae6dafba7023f48d64c178bdc5db2f6567da0c669ebdfc80f7a66f374'


def digest(path):
    need(path.resolve(strict=True)==path and path.is_file() and path.stat().st_nlink==1,'input path')
    raw=path.read_bytes()
    return raw,sha256(raw).hexdigest()


def spec():
    import curve_range
    need(Path(curve_range.__file__).resolve()==HERE/'curve_range.py','module')
    return {'curve_01.jsonl':LOG,'curve_01/all.xml':PIN,
            **{name:digest(HERE/name)[1] for name in
               ['curve_range.py','curve_clock.py','cbr_fx.py','bank_shape.py','deposit_shape.py']}}


def history(data):
    days=tuple(sorted(data))
    need(days and all(type(d) is date and FIRST<=d<=LAST and len(data[d])==12 and
                      all(v is not None and v.is_finite() for v in data[d]) for d in days),'dates')
    values=tuple((d,*(data[d][i] for i in (0,4,8))) for d in days)
    def view(day,extra=False):
        need(type(day) is date and FIRST<=day<=date(2021,12,30) and type(extra) is bool,'morning')
        return values[:bisect_right(days,day-timedelta(days=2+int(extra)))]
    return view


def load(gate):
    pins=spec()
    need(gate(dict(pins)) is True,'active START')
    raw,log=digest(HERE/'curve_01.jsonl')
    need(log==pins['curve_01.jsonl'],'receipt')
    rows=[json.loads(line) for line in raw.splitlines()]
    need(rows[-1]['event']=='PASS' and rows[2]['name']=='all' and rows[2]['sha']==PIN and
         all(rows[0]['code'][k]==v for k,v in pins.items() if k.endswith('.py') and k!='curve_clock.py'),
         'measures')
    body,pin=digest(RAW/'curve_01/all.xml')
    need(pin==pins['curve_01/all.xml'],'data')
    grid=parse(body,FIRST,LAST)
    need(len(grid)==rows[-1]['complete']==1761,'coverage')
    view=history(grid)
    need(spec()==pins and gate(dict(pins)) is True,'closed or changed')
    return view
