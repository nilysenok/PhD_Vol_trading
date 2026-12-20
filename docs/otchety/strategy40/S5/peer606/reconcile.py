"""One independent read of pre-validated S6-06 dictionaries. No files or backtests."""
from itertools import product

from . import decide, charges, ledger, links, weights
from .invariants import Compare, require, same_keys
from .periods import number
from .selection import optional
from .universe import BOOKS, arrange
from .verify_grids import verify_masks

TICKERS=tuple('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())
OBJECTIVES=('sharpe_ew','dohodnost_pct','prosadka_pct','dolya_pribylnyh_dnej_pct')


def scores(rows):
    primary = {p:r for (p,v),r in rows.items() if p in BOOKS}
    same_keys(primary, BOOKS, '25 books')
    ctrl = [v for p,v in rows if p=='CTRL']
    require(len(ctrl)==4 and 'normalized_cut_fullraw' in ctrl,'control views')
    values = {p:[optional(number,row[k]) for k in OBJECTIVES] for p,row in primary.items()}
    def dominates(a,b):
        x,y = values[a], values[b]
        if a==b or None in x or None in y:
            return False
        return all(i>=j for i,j in zip(x,y)) and any(i>j for i,j in zip(x,y))
    def frontier(paths):
        return [p for p in paths if None not in values[p] and not any(
                dominates(q,p) for q in paths)]
    return dict(values=values,full=frontier(BOOKS),day=frontier(BOOKS[1:13]),
                evening=frontier((BOOKS[0],*BOOKS[13:])))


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
    bases, selections, counts = weights.evaluation(d,TICKERS,check)
    votes = decide.report(d,bases)
    return dict(tables=lengths,rows=sum(lengths.values()),goals=goals,calendar=dates,
                decisions=votes,passed=passed,changed_signs=differences,masks=masks,
                day=units,night=night,sales=exits,replacement=cases,D=selections,
                comparisons=counts,checks=check.count,max_error=check.largest,where=check.where)
