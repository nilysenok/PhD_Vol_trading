"""Independent C126 analysis of accepted archived ledgers only."""
import argparse
from datetime import datetime, timezone
import json
from math import fsum
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from analiz124_check import (CARDS, EPS, HERE, ROOT, STATE, SHA, drawdowns, emit, load,
                             price_components, publish, regime, require, verified)
import retro_check as old
from analiz125_check_effects import traces
from analiz126_check_effects import actions, compare, sync_components, new_money

ARCHIVE = ROOT/'data/run/diap_c126_independent_01/selected'
IDS = [p+'-'+s for p in ('CTRL','REF118','AGE','SELL','LAG','PRICEUP','PRICEDOWN','OLDUP','OLDDOWN','OLDLAG') for s in ('S5','S6')]
IDS += [f'S{s}-{i}' for s in (5,6) for i in (1,2,3)]


def inventory(root):
    prov = json.loads(verified(root, 'provenance.json'))
    require(prov['provenance']['role'] == 'independent' and prov['provenance']['round'] == 'C126', 'role')
    rows = list(map(json.loads, verified(root, 'lifecycle.jsonl').splitlines()))
    expected = ['RUN_START','SOURCE_SNAPSHOTS']+['START','SUCCESS']*26+['RUN_SUCCESS']
    require([r['status'] for r in rows] == expected,'lifecycle')
    for row in rows:
        require(row['run_id']==prov['run_id'] and row['provenance_sha256']==prov['provenance_sha256'],'run mix')
    views, attempts = {}, set()
    for key, start, end in zip(IDS, rows[2::2], rows[3::2]):
        record = json.loads(verified(root,end['manifest'],end['manifest_sha256']))
        require(start['name']==end['name']==record['name']=='C126:'+key,'order')
        require(start['attempt_id']==end['attempt_id']==record['attempt_id'],'attempt')
        require(start['attempt_id'] not in attempts,'duplicate attempt')
        attempts.add(start['attempt_id'])
        view = 'normalized_cut_fullraw' if key.startswith('CTRL') else 'primary'
        views[key] = record['views'][view]
    return views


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
    x = frame['positions'].position
    prev = x.groupby(frame['positions'].ticker).shift(fill_value=0.)
    exposed = np.maximum(x,prev)
    require(not ((x != 0.) & (frame['positions'].vremya < old.START)).any(), 'warmup position')
    extra['exposed'] = dict(full=int((exposed==1).sum()), partial=int(((exposed>0)&(exposed<1)).sum()))
    result = dict(trades=trades,metrics=metrics)
    if not name.startswith('CTRL'):
        result['signals'],extra['reasons'] = traces(frame,trades)
        actions(name,frame,result,extra)
        if name.startswith(('S5-','S6-')):
            result['new'] = new_money(result,days)
    extra['sync_parts'] = sync_components(days,extra)
    require(abs(fsum(extra['sync_parts'])-row['sync_dd']) <= EPS,'signed interval')
    return row,result,extra


def derive(root):
    views = inventory(root)
    books, details, data = {}, {}, {}
    for name in ['REF118-S5']+[k for k in IDS if k!='REF118-S5']:
        view = views[name]
        keys = ['dni','rate','trades','best5_selected']
        if not name.startswith('CTRL'):
            keys.extend(['ledger','evening','events','orders','decisions'])
        frame = {k:load(root,view,k) for k in keys}
        frame['positions'] = load(root,view,'positions',['ticker','vremya','position','open','close','div'])
        if name == 'REF118-S5':
            regime(frame['positions'])
        books[name], data[name], details[name] = reduce_book(name,frame,view['metrics'])
        print('checked',name,flush=True)
        del frame
    effects, comparisons = compare(books,data)
    require(len(effects)==6 and len(books)==26 and sum(len(v['pairs']) for v in comparisons.values())==28,
            'diagnostic coverage')
    return dict(books=books,effects=effects),dict(details=details,comparisons=comparisons)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def recorded(prefix,root):
    with prefix.with_suffix('.jsonl').open('x') as journal:
        emit(journal,dict(status='START',stamp=stamp()))
        SHA.clear()
        try:
            for src in ('analiz126_check.py','analiz126_check_effects.py','analiz125_check_effects.py','analiz124_check.py',
                        'analiz124_effects_check.py','retro_check.py'):
                verified(ROOT,str((HERE/src).relative_to(ROOT)))
            verified(ROOT,str((CARDS.parent/'zadaniya/ANALIZ_C126.md').relative_to(ROOT)),
                     'bc76bd700dc1f5d8bfa0e230ace1a066b5264fed84e09bd3b6ad97317ed4ce2c')
            for card, expected in [('C126.md','796b56eae4fb7e10aca6cbe5bfd9ee5d21df9574dd337b024a800188c6ec99fe'),
                                   ('ANALIZ_C126.md','0fd7f072bf45d3756985d4b3d62166c1670ff37addc39ac53522a83015e79544'),
                                   ('ANALIZ_C125.md','f1df4c5dd1ee4006fb003ceb35e012359c0e8cb4a358b6acc566a3c4e30775dc'),
                                   ('C125.md','cb2024b4e43a62ef12edecc47f23513ab430ac09eec11495af7a10672cdba593'),
                                   ('ANALIZ_C124.md','353fcf3d5377e91194537ac66140c195eaec7f16b00b0669e1aa3b4db2fc53f6'),
                                   ('C124.md','aab184fd76ceec5c12d0667342abfad9a63a36b906fb6ff9bbfa826f60e83e82'),
                                   ('RETRO_R_PAIRS.md',None),('RETRO_R_121.md',None)]:
                verified(ROOT,str((CARDS/card).relative_to(ROOT)),expected)
            report, detail = derive(root)
            hashes = publish(prefix,report,detail)
            emit(journal,dict(status='SUCCESS',stamp=stamp(),hashes=hashes,books=len(report['books'])))
        except BaseException as exc:
            emit(journal,dict(status='ERROR',stamp=stamp(),error=repr(exc),sources=SHA))
            raise


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--generated',action='store_true')
    mode.add_argument('--independent',action='store_true')
    args = parser.parse_args()
    if args.generated:
        from analiz126_check_fixture import exercise
        with tempfile.TemporaryDirectory() as temp:
            exercise(Path(temp).resolve(),recorded)
        return
    recorded(STATE/'analiz126_check',ARCHIVE)


if __name__ == '__main__':
    main()
