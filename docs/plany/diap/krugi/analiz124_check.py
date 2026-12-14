"""Read only pre-accepted independent C124 ledgers. No policy or engine imports."""
import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from math import fsum
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from analiz124_effects_check import EPS, entry_routes, evaluate, reasons, require
import retro_check as old

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
STATE = HERE.parent/'state'
ARCHIVE = ROOT/'data/run/diap_c124_independent_01/selected'
CARDS = HERE.parent/'kartochki'
IDS = [p+'-'+s for p in ('CTRL','REF118','EARLY','NOPEER','NEUTRAL','UNCOND') for s in ('S5','S6')]
IDS += [f'S{s}-{i}' for s in (5,6) for i in (1,2,3)]
SHA = {}


def verified(root, rel, expected=None):
    file = root/rel
    require(root in file.parents and file.resolve() == file, 'invalid path')
    payload = file.read_bytes()
    sig = hashlib.sha256(payload).hexdigest()
    SHA[str(file.relative_to(root))] = sig
    require(expected is None or sig == expected, 'SHA '+rel)
    return payload


def inventory(root):
    prov = json.loads(verified(root, 'provenance.json'))
    require(prov['provenance']['role'] == 'independent' and prov['provenance']['round'] == 'C124', 'wrong role')
    rows = list(map(json.loads, verified(root, 'lifecycle.jsonl').splitlines()))
    require([r['status'] for r in rows] == ['RUN_START','SOURCE_SNAPSHOTS']+['START','SUCCESS']*18+['RUN_SUCCESS'], 'lifecycle')
    for row in rows:
        require(row['run_id'] == prov['run_id'] and row['provenance_sha256'] == prov['provenance_sha256'], 'run mix')
    views = {}
    for key, start, end in zip(IDS, rows[2::2], rows[3::2]):
        record = json.loads(verified(root, end['manifest'], end['manifest_sha256']))
        require(start['name'] == end['name'] == record['name'] == 'C124:'+key, 'order')
        require(start['attempt_id'] == end['attempt_id'] == record['attempt_id'], 'attempt')
        view = 'normalized_cut_fullraw' if key.startswith('CTRL') else 'primary'
        views[key] = record['views'][view]
    return views


def load(root, view, key, columns=None):
    info = view['artifacts'][key]
    data = verified(root, info['path'], info['sha256'])
    rows = pd.read_parquet(BytesIO(data), columns=columns)
    require(len(rows) == info['rows'], 'row count '+key)
    return rows


def regime(pos):
    old.REGIME.clear()
    frame = pos.groupby([pos.vremya.dt.normalize(), 'ticker']).close.last().unstack()
    require(len(frame.columns) == 17 and frame.index[0].year == 2014, 'regime population')
    values = (frame.shift(1)/frame.shift(21)-1)
    med = values.median(axis=1).where(values.count(axis=1) >= 9)
    for d, val in med.items():
        old.REGIME[d] = 'unknown' if pd.isna(val) else 'down' if val < 0 else 'up' if val > 0 else 'flat'


def drawdowns(d):
    values = d.pivot(index='den', columns='ticker', values='net').sort_index().fillna(0.)
    sync = (values < 0).sum(axis=1) >= 3
    total = values.sum(axis=1)
    dd = {}
    for k in values:
        curve = values[k].cumsum()
        below = curve-curve.cummax()
        end = below.idxmin()
        start = curve.loc[:end].idxmax()
        mask = (values.index > start) & (values.index <= end)
        require(abs(fsum(values.loc[mask,k])-below.min()) <= EPS, 'DD attribution')
        dd[k] = dict(start=str(start.date()), end=str(end.date()), dd=float(below.min()),
                     sync_dd=fsum(values.loc[sync & mask,k]))
    return dict(drawdowns=dd, curve={str(d.date()): v for d,v in total.items()},
                worst_date=str(total.idxmin().date()), positive=fsum(total[total>0]),
                loss=fsum(total[total<0]), negative_sync=fsum(total[(total<0) & sync]))


def price_components(pos, trades, days):
    pieces, carried = [], {}
    clocks = {str(i): [] for i in range(4)}
    sizes = dict(partial=0, full=0)
    for t, bars in pos.groupby('ticker'):
        pieces.append(old.contribution(bars))
        bars = old.period(bars,'vremya')
        x = bars.position.to_numpy(float)
        prev = np.r_[0., x[:-1]]
        sizes['partial'] += int(((x > 0) & (x < 1)).sum())
        sizes['full'] += int((x == 1).sum())
        dates = bars.vremya.dt.normalize()
        gap = prev*np.log(bars.open/bars.close.shift(fill_value=1.))
        net = gap+x*np.log(bars.close/bars.open)+prev*.87*bars['div']-.0005*np.abs(x-prev)
        saved = days.loc[days.ticker == t].set_index('den').sort_index()
        require(saved.index.equals(pd.DatetimeIndex(dates.unique())), 'day mismatch')
        np.testing.assert_allclose(net.groupby(dates).sum(), saved.net, rtol=0, atol=EPS)
        for key, series in net.groupby(np.searchsorted([11,14,18],bars.vremya.dt.hour,side='right')):
            clocks[str(key)].append(fsum(series))
        starts = ~dates.duplicated()
        stamps = pd.DatetimeIndex(bars.vremya[starts])
        jumps = gap[starts].to_numpy()
        for row in trades.loc[trades.ticker == t].itertuples():
            first = stamps.searchsorted(row.vhod.normalize()+pd.Timedelta(days=1))
            end = len(stamps) if pd.isna(row.vyhod) else stamps.searchsorted(row.vyhod, side='right')
            if first < end:
                carried[t,row.vhod] = fsum(jumps[first:end])
    require(len(pieces) == 17, 'position count')
    amounts = dict(zip(old.FIELDS, map(fsum,zip(*pieces))))
    return amounts, carried, sizes, {k:fsum(v) for k,v in clocks.items()}


def reduce_book(name, frame, metrics):
    trades = frame['trades'].copy()
    for col in ('vhod','vyhod'):
        trades[col] = pd.to_datetime(trades[col])
    require(len(old.period(trades,'vhod')) == len(trades), 'entry window')
    chosen = frame['best5_selected']
    count = max(1, round(.05*len(trades))) if len(trades) else 0
    ranking = trades.sort_values(['rezultat','vhod','ticker'], ascending=[False,True,True],kind='stable')
    require(trades.trade_id.is_unique and list(ranking.trade_id[:count]) == list(chosen.trade_id), 'W5')
    trades['rest'] = trades.rezultat.mask(trades.trade_id.isin(chosen.trade_id),0.)
    days = old.period(frame['dni'],'den').copy()
    roll = old.summaries(days, chosen.rezultat)
    old.slice_book(name, days, trades)
    rates = frame['rate'].set_index('date',verify_integrity=True).rate
    calendar = pd.DatetimeIndex(days.den.unique()).sort_values()
    cost = rates.reindex(calendar)*calendar.to_series().diff().dt.days.fillna(1.)/365
    require(np.isfinite(cost).all(), 'rate')
    days['rf'] = days.eksp*days.den.map(cost)
    extra = drawdowns(days)
    components, nights, sizes, clock = price_components(frame['positions'],trades,days)
    dd = extra['drawdowns'].values()
    row = dict(net=roll['net'], fee=roll['fees'], tr=roll['entries'], sync_loss=roll['sync_loss'],
               K=fsum(trades.rest), X=roll['net']-fsum(days.rf), slices=old.SLICES[name],
               dd=fsum(v['dd'] for v in dd), sync_dd=fsum(v['sync_dd'] for v in dd), **components)
    require(row['tr'] == len(trades) and abs(row['dd']*100/17-metrics['prosadka_pct']) <= EPS,'tr or DD')
    require(abs(row['body']+row['gap']+row['div']-row['fee']-row['net']) <= EPS, 'money')
    require(abs(row['K']+roll['top5']-row['net']) <= EPS, 'K')
    extra.update(roll, sizes=sizes, bar_net=clock, cost=fsum(days.rf), metrics=metrics,
                 early=fsum(trades.rezultat[trades.vhod.dt.hour<18]),
                 late=fsum(trades.rezultat[trades.vhod.dt.hour>=18]))
    result = dict(trades=trades, metrics=metrics, carried=nights,
                  cost={t:g.set_index('den').rf.sort_index() for t,g in days.groupby('ticker')})
    if not name.startswith('CTRL'):
        result.update(ledger=frame['ledger'], probes=frame['probes'])
        extra['reasons'] = reasons(frame)
        require(set(entry_routes(result)) == set(zip(trades.ticker,trades.vhod)), 'entry identities')
    return row, result, extra


def derive(root):
    views = inventory(root)
    books, details, data = {}, {}, {}
    for name in ['REF118-S5']+[k for k in IDS if k != 'REF118-S5']:
        view = views[name]
        keys = ['dni','rate','trades','best5_selected']
        if not name.startswith('CTRL'):
            keys.extend(['ledger','probes','orders','decisions'])
        frame = {k: load(root,view,k) for k in keys}
        frame['positions'] = load(root,view,'positions',['ticker','vremya','position','open','close','div'])
        if name == 'REF118-S5':
            regime(frame['positions'])
        books[name], data[name], details[name] = reduce_book(name,frame,view['metrics'])
        print('checked',name,flush=True)
        del frame
    effects, comparisons = evaluate(books,data)
    return dict(books=books,effects=effects), dict(details=details, comparisons=comparisons)


def emit(f, row):
    f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
    f.flush()
    os.fsync(f.fileno())


def publish(prefix, report, detail):
    hashes = {}
    for tail, data in [('.json',report),('_details.json',detail),('_sha256.json',SHA)]:
        path = Path(str(prefix)+tail)
        with path.open('x') as out:
            emit(out,data)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--generated',action='store_true')
    mode.add_argument('--independent',action='store_true')
    args = parser.parse_args()
    if args.generated:
        from analiz124_check_fixture import exercise
        with tempfile.TemporaryDirectory() as temp:
            generated = Path(temp).resolve()
            def exercise_journal(source):
                prefix = source/'success'
                recorded(prefix, source)
                rows = list(map(json.loads, prefix.with_suffix('.jsonl').read_text().splitlines()))
                require([r['status'] for r in rows] == ['START','SUCCESS'], 'success journal')
                try:
                    recorded(source/'failure', source/'missing')
                except FileNotFoundError:
                    pass
                failures = list(map(json.loads,(source/'failure.jsonl').read_text().splitlines()))
                require([r['status'] for r in failures] == ['START','ERROR'], 'failure journal')
                for r in rows+failures:
                    require(datetime.fromisoformat(r['stamp']).tzinfo == timezone.utc, 'UTC')
                print('PASS synthetic UTC START, SUCCESS and ERROR')
                return tuple(json.loads((source/name).read_text()) for name in ('success.json','success_details.json'))
            def run_once(source):
                return derive(source) if (source/'success.json').exists() else exercise_journal(source)
            exercise(generated, run_once, publish)
        days = pd.DataFrame([(str(i),pd.Timestamp(2018,1,j+1),value)
            for i,series in enumerate(([1.,-2.,1.], [1.,-2.,1.], [1.,-2.,1.], [1.,1.,-3.]))
            for j,value in enumerate(series)],columns=['ticker','den','net'])
        table = drawdowns(days)
        require(table['loss'] == -5 and table['negative_sync'] == -5, 'signed loss')
        require(fsum(v['sync_dd'] for v in table['drawdowns'].values()) == -6, 'peak-to-trough')
        require(fsum(v['dd'] for v in table['drawdowns'].values()) == -9, 'separate drawdowns')
        print('PASS generated DD, synchronous loss')
        return
    recorded(STATE/'analiz124_check_02', ARCHIVE)


def recorded(prefix, root):
    with prefix.with_suffix('.jsonl').open('x') as journal:
        stamp = lambda: datetime.now(timezone.utc).isoformat()
        emit(journal,dict(status='START',stamp=stamp()))
        try:
            for src in ('analiz124_check.py','analiz124_effects_check.py','retro_check.py'):
                verified(ROOT,str((HERE/src).relative_to(ROOT)))
            for card, expected in [('ANALIZ_C124.md','353fcf3d5377e91194537ac66140c195eaec7f16b00b0669e1aa3b4db2fc53f6'),
                                   ('C124.md','aab184fd76ceec5c12d0667342abfad9a63a36b906fb6ff9bbfa826f60e83e82'),
                                   ('RETRO_R_PAIRS.md',None),('RETRO_R_121.md',None)]:
                verified(ROOT,str((CARDS/card).relative_to(ROOT)),expected)
            report, detail = derive(root)
            hashes = publish(prefix,report,detail)
            emit(journal,dict(status='SUCCESS',stamp=stamp(),hashes=hashes,books=len(report['books'])))
        except BaseException as exc:
            emit(journal,dict(status='ERROR',stamp=stamp(),error=repr(exc),sources=SHA))
            raise


if __name__ == '__main__':
    main()
