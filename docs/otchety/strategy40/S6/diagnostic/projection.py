"""Authenticated daily net and calendar projections. No resampling or fill."""
from io import BytesIO
import math
import pandas as pd
from envelope import SYMBOLS,require,sha

NAMES = ['BASE','DAY','LEFT','OLD','REF118','RIGHT','T']


def old_axes(old,expected):
    require(old['m']==156 and old['N']==9459+11075,'legacy header')
    for s in 'AB':
        rows = old[s]['rows']
        require(set(rows)==expected,'old key set')
        for k,r in rows.items():
            for a,n in [('Y',7),('P',17)]:
                values = r[a]['values']
                require(isinstance(values,list) and len(values)==n
                        and all(type(x) is float and math.isfinite(x) for x in values),'old axis')
                require(abs(math.fsum(values)-r[a]['total'])<=2e-12,'old total')
            require(abs(r['Y']['total']-r['P']['total'])<=2e-12,'old axes')
    return old


def unpack(daily,calendars):
    require(set(calendars)==set(NAMES) and sorted(daily.p.unique())==NAMES,'policy coverage')
    require(daily[['p','i','d','net']].notna().all().all() and set(daily.i)==set(SYMBOLS)
            and daily.d.dt.year.between(2015,2021).all()
            and daily.d.dt.normalize().equals(daily.d) and daily.d.max()<=pd.Timestamp('2021-12-30'),
            'daily evidence')
    panel = {}
    for p,frame in daily.groupby('p'):
        selected = frame[['d','i','net']].rename(columns={'d':'den','i':'ticker'}).copy()
        selected['ticker'] = selected.ticker.astype(object)
        panel['C131:'+p+'-S6'] = dict(source_calendar=calendars[p],dni=selected)
    return panel


def read_proj(base,plan,checked_bytes):
    def load(f,keys):
        raw = checked_bytes(base/f)
        require(sha(raw)==plan[f],'daily SHA')
        return pd.read_parquet(BytesIO(raw),columns=keys)
    calendars = {}
    for key in NAMES:
        token = 'id_'+('C131:'+key+'-S6').encode().hex()+'_'
        matches = [f for f in plan if f.startswith('selected/'+token)
                   and f.endswith('/primary/source_calendar.parquet')]
        require(len(matches)==1,'calendar path')
        calendars[key] = load(matches[0],['date'])
    return unpack(load('analysis/daily.parquet',['p','d','i','net']),calendars)
