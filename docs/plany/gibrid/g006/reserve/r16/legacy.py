"""Post-freeze provenance and post-evaluation legacy checks (R16-A)."""
from pathlib import PurePosixPath
from collections import Counter
from decimal import Decimal
from numeric import I
from io16 import read, digest, SOURCE, EXPECTED, path_for

LEDGER_SHA = '701c45b9835801793d0ae74a391bbe5a873a48ae6a099a2d06d003fd50f342bb'


def metadata(forecasts, mus, codes):
    byblock, _ = read('by_block', ('branch','block','h','file','rows','sha'))
    frozen, _ = read('frozen', ('file','rows','sha'))
    manifest, _ = read('manifest', ('path','sha'))
    count = Counter((r['branch'],r['block'],r['h']) for r in forecasts)
    matches = 0
    for r in byblock:
        name = PurePosixPath(r['file']).name.removesuffix('.csv.gz').removesuffix('.csv')
        if name not in ('forecasts','mu','codes','rounding'):
            raise ValueError('unexpected by_block file')
        if (r['branch'],r['block'],r['h']) not in count:
            raise ValueError('unexpected metadata block')
        if name in ('forecasts','mu','codes'):
            if int(r['rows']) != count[r['branch'],r['block'],r['h']]:
                raise ValueError('by_block row count')
            matches += 1
    if matches != 54:
        raise ValueError('expected 54 comparable by_block records')
    for r in frozen:
        name = PurePosixPath(r['file']).name.removesuffix('.csv.gz').removesuffix('.csv')
        if name in ('forecasts','mu','codes'):
            if int(r['rows']) != len(forecasts) or r['sha'] != EXPECTED[name]:
                raise ValueError('frozen source certificate mismatch')
    for r in manifest:
        name = PurePosixPath(r['path']).name.removesuffix('.csv.gz').removesuffix('.csv')
        if name in EXPECTED and r['sha'] != EXPECTED[name]:
            raise ValueError('manifest source certificate mismatch')
    return matches


def near(actual, expected):
    a, e = Decimal(actual), Decimal(expected)
    if abs(a-e) > Decimal('1e-12') + Decimal('1e-12')*abs(e):
        raise ArithmeticError('legacy numerical export mismatch')


def old_registry(losses, newledger):
    # Only called after all own M0 and R16 aggregates were already written.
    EXPECTED['R15A_EARLY_LEDGER'] = LEDGER_SHA
    try:
        path = path_for('R15A_EARLY_LEDGER')
        if digest(path) != LEDGER_SHA:
            raise ValueError('legacy ledger SHA mismatch')
        rows, _ = read('R15A_EARLY_LEDGER', ('branch','block','h','kind','rule','ticker','m17'))
    finally:
        EXPECTED.pop('R15A_EARLY_LEDGER', None)
    lookup = {}
    for r in rows:
        if r['ticker'] != 'ALL':
            continue
        if not ((r['kind']=='loss' and r['rule'] in ('W','L','R','A','H')) or
                (r['kind']=='contrast' and r['rule'] in ('L/W','R/W','A/W'))):
            continue
        k = tuple(r[x] for x in ('branch','block','h','kind','rule'))
        if k in lookup:
            raise ValueError('legacy duplicate')
        lookup[k] = r
    comparisons = 0
    for r in losses:
        old = lookup[r['branch'],r['block'],'22','loss',r['rule']]
        if 'qlike' in r:
            near(r['qlike'],old['m17'])
        elif old['m17'] not in ('','NA','nan'):
            raise ValueError('legacy missing status differs')
        comparisons += 1
    for r in newledger:
        if r['kind'] != 'reference' or r['rule'] == 'M0_H/W':
            continue
        old = lookup[r['branch'],r['block'],'22','contrast',r['rule'][3:]]
        if 'D' in r:
            for k, target in (('D','m17'),('P','P'),('J','J')):
                near(r[k],old[target])
        elif old['m17'] not in ('','NA','nan'):
            raise ValueError('legacy contrast availability differs')
        comparisons += 1
    if comparisons != 144:
        raise ValueError('90 loss plus 54 contrast checks expected')
    return comparisons
