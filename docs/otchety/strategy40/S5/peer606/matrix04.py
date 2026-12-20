"""Matrix trial 04. Import natural and bind all three prior attempts."""
from . import matrix03
import inspect
import json
import sys
from itertools import product

from . import charges, ledger, links, weights, decide, reconcile, partial, matrix02
from .invariants import Compare, require, same_keys, natural
from .labels import translate, preserved
from .matrix import HERE, DIRECTORY, grants, seals, read, versioned, digest, decode
from .matrix02 import sides
from .periods import number
from .reconcile import scores, TICKERS
from .record import packed,receipt
from .selection import check_selection, optional
from .universe import D_KEYS, BANDS, STAGES, BOOKS, arrange
from .verify_grids import verify_masks
from .weights import means, by_stratum, FIELDS, balance, common_effects

STOP = '0b3d4db7f4708b4aaa9991516ac88f4582d53f022ebecd9f4695de50754ced52'
ADDED = ('matrix04.py','mock_packet.py','test_full_peer_s606.py','MATRIX04.md')


def evaluation(d, symbols, check):
    bases, contributions, totals = check_selection(d['sensitivity'],symbols,'weight',check)
    effects = {}
    for triple in D_KEYS:
        key = '/'.join(triple)
        base = bases[triple]
        cond = d['matched'][triple]
        require(natural(cond['weight'])==base.mass, triple,'matched mass')
        by_side = {s:means(d,triple,s,base,check) for s in BANDS}
        count = by_stratum(d['strata'], contributions[triple], triple, by_side, base.mass, check)
        stats = dict(mass=base.mass,symbols=count,stable=base.stable,
                     signs=base.signs, value=optional(number,cond['D']))
        effects[key] = stats
        if not base.mass:
            require(all(cond[k]=='' for k in (*FIELDS,'D','m1','m2')),key,'undefined')
            continue
        check.close(stats['value'], base.values[0], (key,'original D'))
        balance(cond,check,key)
        sides = tuple(by_side[k]['weighted'] for k in BANDS)
        for k in FIELDS:
            check.close(number(cond[k]),number(sides[0][k])-number(sides[1][k]),(key,k))
        for name,side in zip(('m1','m2'),sides):
            check.close(number(cond[name]),number(side['net']),(key,name))
        check.close(stats['value'],number(cond['net']), (key,'net and D'))
        changes = [[number(by_side[s][k]['net']) for s in BANDS] for k in STAGES]
        drop, weighting = common_effects(*changes,check,key)
        stats.update(attrition=drop, weight_change=weighting, before=changes[0],
                     kept=changes[1], weighted=changes[2], fee=number(cond['fee']),
                     gross=number(cond['gross']), xs=number(cond['xs']))
    return bases, effects, dict(totals), partial.verify(d,check)


def audit(tables, count):
    check = Compare()
    d = arrange(tables)
    lengths = {k:len(rows) for k,rows in tables.items()}
    for k in ('loss_pairs','drawdown'):
        index = tuple(BOOKS) if k=='loss_pairs' else range(25)
        same_keys(d[k],product(index,TICKERS),k)
    goals = scores(d['scores'])
    totals, dates = ledger.periods(d,TICKERS,check)
    ledger.cuts(d,totals,check)
    ledger.overlap(d,check)
    passed, differences = ledger.pair_decomposition(
        d['pairs'],d['composition'],d['omissions'],TICKERS,check)
    masks = verify_masks(d['omissions'],d['masks'],d['pairs'],TICKERS,count,check)
    units = charges.verify_amounts(d['amounts'],check)
    night = charges.verify_evening(d['evening'],d['amounts'],check)
    charges.compare_days(d['amounts'],totals,check)
    links.daily_checks(d,totals,check)
    exits = links.sales(d,check)
    cases = links.replacement(d,check)
    bases, selections, counts, fractions = evaluation(d,TICKERS,check)
    votes = decide.report(d,bases)
    return dict(tables=lengths,rows=sum(lengths.values()),goals=goals,calendar=dates,
                decisions=votes,passed=passed,changed_signs=differences,masks=masks,
                day=units,night=night,sales=exits,replacement=cases,D=selections,
                comparisons=counts,boundaries=fractions,checks=check.count,max_error=check.largest,where=check.where)


def work(pins):
    require(inputs()==pins,'program drift before read')
    bindings=seals(grants())
    data={f:read(DIRECTORY/(f+'.csv')) for f in bindings}
    tables=decode(data,bindings)
    backup=digest(packed(tables))
    converted, counts=translate(tables)
    result=audit(converted,None)
    preserved(tables,converted)
    require(backup==digest(packed(tables)) and tables==decode(data,bindings),
            'untouched source cells')
    require(inputs()==pins and seals(grants())==bindings,'binding drift')
    return dict(**result,files={k:s.digest for k,s in bindings.items()},
                statuses=counts,original=backup,side_sign_changes=sides(tables))


def unchanged():
    previous = inspect.getsource(weights.evaluation).split("    for k,row in d['boundaries'].items():")[0]
    require(inspect.getsource(evaluation)==previous+
            '    return bases, effects, dict(totals), partial.verify(d,check)\n','selection code')
    expected=inspect.getsource(reconcile.audit).replace(
        'bases, selections, counts = weights.evaluation',
        'bases, selections, counts, fractions = evaluation').replace(
        'comparisons=counts,','comparisons=counts,boundaries=fractions,')
    require(inspect.getsource(audit)==expected,'audit code')
    require(inspect.getsource(work)==inspect.getsource(matrix02.work),'reader code')



def inputs():
    unchanged()
    old=matrix03.inputs()
    for name in ('evaluation','audit','work','unchanged'):
        require(inspect.getsource(globals()[name])==inspect.getsource(getattr(matrix03,name)),
                'drift in 03',name)
    prior=versioned(HERE/'matrix03.jsonl','5ec77846f')
    require(digest(prior)==STOP,'stop03')
    start, stop = map(json.loads,prior.splitlines())
    require(start['event']=='START' and stop['event']=='STOP' and
            start['calls']==stop['calls']==0 and start['scope']['folder']==DIRECTORY.name
            and stop['error']=='NameError' and start['pins']==old,'reason 03')
    return {**old,**{f:digest(versioned(HERE/f,'HEAD')) for f in ADDED},'matrix03.jsonl':STOP}


def run():
    initial=inputs()
    return receipt(HERE/'matrix04.jsonl',initial,
                   dict(label='matrix_01',folder=DIRECTORY.name,files=39,rows=69048,trial='04'),
                   lambda:work(initial))


if __name__=='__main__':
    require(sys.argv[1:]==['04'],'only 04')
    print(run())
