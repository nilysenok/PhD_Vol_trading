"""Independent C130 analysis of accepted archived ledgers only."""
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
from analiz126_check_effects import sync_components
from analiz130_check_effects import compare
from analiz130_check_features import actions

ARCHIVE = ROOT/'data/run/diap_c130_independent_01/selected'
IDS = ('CTRL-S5 CTRL-S6 REF118-S5 REF118-S6 HOME-S5 PRICE-S5 SIZE-S5 TOTAL-S5 '
       'UP-S6 ORDER-S6 BIG-S6 COUNT-S6 DISCOUNT-S6 MAJ-S6 S5-1 S6-1 S6-2').split()


def inventory(root):
    prov = json.loads(verified(root, 'provenance.json'))
    require(prov['provenance']['role'] == 'independent' and prov['provenance']['round'] == 'C130', 'role')
    rows = list(map(json.loads, verified(root, 'lifecycle.jsonl').splitlines()))
    expected = ['RUN_START','SOURCE_SNAPSHOTS']+['START','SUCCESS']*17+['RUN_SUCCESS']
    require([r['status'] for r in rows] == expected,'lifecycle')
    for row in rows:
        require(row['run_id']==prov['run_id'] and row['provenance_sha256']==prov['provenance_sha256'],'run mix')
    views, attempts = {}, set()
    for key, start, end in zip(IDS, rows[2::2], rows[3::2]):
        record = json.loads(verified(root,end['manifest'],end['manifest_sha256']))
        require(start['name']==end['name']==record['name']=='C130:'+key,'order')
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
        active = days[days.eksp>0]
        wins = fsum((g.net>0).mean() for _,g in active.groupby('ticker'))*100/17
        require(abs(wins-metrics['dolya_pribylnyh_dnej_pct'])<=EPS,'day share')
        actions(name,frame,result,extra,days)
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
            if not name.startswith('REF118'):
                keys.append('audit')
        frame = {k:load(root,view,k) for k in keys}
        frame['positions'] = load(root,view,'positions',['ticker','vremya','position','open','close','div'])
        if name == 'REF118-S5':
            regime(frame['positions'])
        books[name], data[name], details[name] = reduce_book(name,frame,view['metrics'])
        print('checked',name,flush=True)
        del frame
    effects, comparisons = compare(books,data)
    require(len(effects)==3 and len(books)==17 and sum(len(v['pairs']) for v in comparisons.values())==16,
            'diagnostic coverage')
    return dict(books=books,effects=effects),dict(details=details,comparisons=comparisons)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def recorded(prefix,root):
    with prefix.with_suffix('.jsonl').open('x') as journal:
        emit(journal,dict(status='START',stamp=stamp()))
        SHA.clear()
        try:
            for src in ('analiz130_check.py','analiz130_check_effects.py','analiz130_check_features.py','analiz128_check_features.py','analiz126_check_effects.py','analiz124_check.py',
                        'analiz124_effects_check.py','retro_check.py'):
                verified(ROOT,str((HERE/src).relative_to(ROOT)))
            verified(ROOT,str((CARDS.parent/'zadaniya/ANALIZ_C130.md').relative_to(ROOT)),
                     'ff3d3bf686fe9ac223e22516c9459b9429ac21f096b425f1bcb621379821e01e')
            for card, expected in [('C130.md','523993bd08d2361a0d85b8eba7d4011dcb7e5cf30766c7f37d654138765fc5c0'),
                                   ('ANALIZ_C130.md','416a2f4dac5022093cbe63c341709756efb08719bedca94b64c21e82df59c33c'),
                                   ('C128.md','242bf2a6dda02bb00be16765121df0e7d90dd6097e59f258980f42f9a9cd6586'),
                                   ('ANALIZ_C128.md','d21972a750b9e9a33197eab66be854c4eacb4d5f2b3b4b7fd2187b90585fec2f'),
                                   ('C126.md','796b56eae4fb7e10aca6cbe5bfd9ee5d21df9574dd337b024a800188c6ec99fe'),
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
        from analiz130_check_fixture import exercise
        with tempfile.TemporaryDirectory() as temp:
            exercise(Path(temp).resolve(),recorded)
        return
    recorded(STATE/'analiz130_check',ARCHIVE)


if __name__ == '__main__':
    main()
