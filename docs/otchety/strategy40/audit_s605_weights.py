"""Cross-check S6-05 artificial matches via integer numerators under each omission."""
from collections import Counter, defaultdict
from fractions import Fraction
from math import lcm

from audit_c131 import demand

PAIRS = ('A_AJ','A_AF','B_BF','C_CF','C_CG','C_CS','CG_CF')
PERIODS = {'R1':range(2015,2019),'R2':range(2019,2022)}


def counts(rows):
    return dict(buys=len(rows),papers=len({r[0] for r in rows}),dates=len({r[1] for r in rows}))


def compare(rows,saved):
    """Integer weighted mean per side. One denominator for both sides and all strata."""
    cells = defaultdict(lambda: [[],[]])
    for ticker,day,band,side,value in rows:
        cells[ticker,band][side].append(value)
    matched = {k:v for k,v in cells.items() if all(v)}
    inventory = [[t,b,len(x),len(y),min(len(x),len(y))] for (t,b),(x,y) in sorted(matched.items())]
    mass = sum(r[-1] for r in inventory)
    demand(mass==saved['weight'] and len(matched)==saved['cells']
           and inventory==saved['inventory'],'common cells')
    for i,side in enumerate(('left','right')):
        before = [r for r in rows if r[3]==i]
        after = [r for r in before if (r[0],r[2]) in matched]
        c = counts(after)
        demand(counts(before)==saved['all_'+side] and
               dict(c,enough=c['dates']>=20 and c['papers']>=5)==saved[side],'matched support')
    if not mass:
        demand(all(saved[k] is None for k in ('m1','m2','D','sign')),'empty effect')
        return
    scale = lcm(*(len(leg)*v.denominator for pair in matched.values() for leg in pair for v in leg))
    sums = [0,0]
    for pair in matched.values():
        size = min(map(len,pair))
        for i,leg in enumerate(pair):
            sums[i] += sum(size*v.numerator*(scale//(v.denominator*len(leg))) for v in leg)
    a,b = [Fraction(10000*v,mass*scale) for v in sums]
    demand((float(a),float(b),float(a-b),(a>b)-(a<b))==
           tuple(saved[k] for k in ('m1','m2','D','sign')),'matched effect')


def check_matches(rights,ranks,family):
    by_key = {(r['ticker'],r['den'].date()):r for r in rights}
    tickers = {k[0] for k in by_key}
    demand(len(tickers)==17 and len(by_key)==len(rights),'universe')
    trades = {(r['path'],r['ticker'],r['vhod'].date()):Fraction(r['value']) for r in ranks}
    demand(len(trades)==len(ranks),'ambiguous purchase')
    demand(set(family)=={p+'_'+period for p in PAIRS for period in PERIODS},'D roster')
    results = Counter()
    for pair in PAIRS:
        center,ref = pair.split('_')
        filled = {(t,d) for (t,d),r in by_key.items() if r['fill_'+ref]}
        demand(filled=={(t,d) for p,t,d in trades if p==ref},'missing control')
        for part,years in PERIODS.items():
            tests = family[pair+'_'+part]
            demand(set(tests)==tickers|set(map(str,years))|{'all'},'omissions')
            rows = []
            for t,d in sorted(filled):
                if d.year not in years:
                    continue
                r = by_key[t,d]
                h = Fraction(r['h_'+center[0]])
                band = 1+int(h>Fraction(1,2))
                demand(h>0 and band==r['band_'+center[0]],'distance')
                rows.append((t,d,band,int(not r[center]),trades[ref,t,d]))
            for k,saved in tests.items():
                sample = [r for r in rows if r[0]!=k and str(r[1].year)!=k]
                compare(sample,saved)
                results['full' if k=='all' else 'omit'] += 1
                results['absent'] += int(saved['sign'] is None)
                results['zero'] += int(saved['sign']==0)
    demand(results['full']==14 and results['omit']==287,'D counts')
    return dict(results)
