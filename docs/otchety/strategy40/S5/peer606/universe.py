"""Structural expectations from the approved static S6-06 dictionary only."""
from itertools import combinations, product
from .invariants import natural, require, same_keys

DAY = ('Q', 'T', 'RH', 'Z', 'AD', 'A', 'BZ', 'B', 'CP', 'CF', 'CU', 'C')
JOINT = tuple('E_' + name for name in DAY)
BOOKS = ('REF', *DAY, *JOINT)
PART = ('R1', 'R2')
ALL = (*PART, 'R')
YEARS = {'R1': (2015, 2016, 2017, 2018), 'R2': (2019, 2020, 2021)}
NAMES = frozenset(range(25))
RANKS = (1, 5, 10)
FIELDS = ('gn', 'gi', 'b', 'dv', 'fee', 'net', 'xs', 'common', 'overlap')
RATES = ('X', 'K')
CUTS = ('only_a', 'only_b', 'rank', 'common', 'carry')
SOURCES = ('same', 'exit', 'entry', 'only_a', 'only_b')
MAIN = {'A': ('Q','T','Z','AD'), 'B': ('Q','T','RH','Z','BZ'), 'C': ('Q','T','CP','CF','CU')}
DIRECT = {'A': ('Z','AD'), 'B': ('RH','BZ'), 'C': ('CF','CU')}
MORE = {'RH': ('T',), 'AD': ('Z',), 'BZ': ('RH','Z'), 'CF': ('CP',), 'CU': ('CF',)}
BANDS = ('left', 'right')
STAGES = ('before', 'kept', 'weighted')


def extend(pairs):
    return tuple((prefix + a, prefix + b)
                 for a, controls in pairs.items() for b in controls for prefix in ('', 'E_'))


CORE = extend(MAIN)
REF = tuple(('E_'+a, 'REF') for a in MAIN)
PRIMARY = (*CORE, *REF)
EXTRA = extend(MORE)
ALL_PAIRS = (*PRIMARY, *EXTRA)
D = extend(DIRECT)
MORNING = (*CORE, *EXTRA, *zip(JOINT, DAY))
NUMERIC = tuple((BOOKS.index(a), BOOKS.index(b)) for a, b in ALL_PAIRS)
UNORDERED = tuple(combinations(range(25), 2))
STAT_KEYS = tuple((a, b, part, metric) for (a, b), part, metric in product(PRIMARY, PART, RATES))
D_KEYS = tuple((a, b, part) for (a, b), part in product(D, PART))
TABLES = {
    'scores': 'p view', 'days': 'p field key', 'hours': 'p field key',
    'ticker_year': 'i t year', 'ticker_quarter': 'i t quarter', 'trades': 'p field key',
    'quantiles': 'p field key measure', 'drawdown': 'i t', 'loss_counts': 'p n',
    'loss_pairs': 'p ticker', 'S': 'i p', 'C': 'i period', 'V': 'a b p kind',
    'P': 'i j part field', 'O': 'i j part', 'pairs': 'a b part',
    'composition': 'a b part group', 'omissions': 'a b part metric axis key',
    'masks': 'a b part metric grid mask', 'calendar': 'part kind reason',
    'funnel': 'path part stage', 'events': 'path part category stage', 'price': 'path part leg',
    'state': 'path session part state', 'execution': 'path session part state reason own',
    'time': 'path session part own',
    'morning': 'left right part a b free_a free_b fill_a fill_b',
    'replacement': 'path part case status', 'reservation': 'path part',
    'amounts': 'path part group', 'evening': 'path part', 'sales': 'path part sale',
    'support': 'center control part group', 'tests': 'center key',
    'sensitivity': 'a control part omission', 'matched': 'a control part',
    'means': 'a control part side stage', 'boundaries': 'a control part side stage tag',
    'strata': 'a control part side ticker band',
}
COUNTS = {'scores':29, 'drawdown':425, 'loss_counts':450, 'loss_pairs':425,
          'S':75, 'C':200, 'V':645, 'P':8100, 'O':900, 'pairs':86, 'composition':430,
          'omissions':2976, 'masks':17856, 'reservation':75, 'amounts':300, 'evening':36,
          'support':290, 'tests':202, 'sensitivity':516, 'matched':24, 'means':144}


def support_keys():
    for a, b in CORE:
        dual = (a.removeprefix('E_'), b.removeprefix('E_')) in {('A','T'),('C','T')}
        groups = ('left','right','bought_left','bought_right') if dual else (
            'both','right','bought_inside','bought_right')
        if (a,b) in D:
            groups += ('D_left','D_right')
        for part, group in product(PART, groups):
            yield a,b,part,group
    for part in PART:
        for a,b in REF:
            yield a,b,part,'added'
        for a, prefix in product(MAIN, ('', 'E_')):
            yield prefix+a,'TIME',part,'prompt'


def mask_keys():
    for stat in STAT_KEYS:
        for grid, size in (('B7',128),('B4',16)):
            for mask in range(size):
                yield *stat, grid, mask


def full_keys():
    return {
        'loss_counts': product(BOOKS, range(18)),
        'S': product(range(25), RANKS),
        'V': ((*pair, rank, kind) for pair, rank, kind in product(NUMERIC, RANKS, SOURCES)),
        'P': ((*pair, part, field) for pair, part, field in product(UNORDERED, ALL, FIELDS)),
        'O': ((*pair, part) for pair, part in product(UNORDERED, ALL)),
        'pairs': ((*pair, part) for pair, part in product(ALL_PAIRS, PART)),
        'composition': ((*pair, part, group) for pair, part, group in product(ALL_PAIRS, PART, CUTS)),
        'masks': mask_keys(),
        'reservation': product(BOOKS, ALL),
        'amounts': product(BOOKS, ALL, ('all','DAY','NIGHT','prompt')),
        'evening': product(JOINT, ALL),
        'support': support_keys(),
        'matched': D_KEYS,
        'means': ((*triple, side, stage) for triple, side, stage in product(D_KEYS, BANDS, STAGES)),
    }


def typed_key(table, row):
    keys = TABLES[table].split()
    as_int = {'i', 'j', 'mask', 'n', 'year'}
    if table in ('S','V'):
        as_int.add('p')
    if table == 'V':
        as_int.update(('a','b'))
    return tuple(natural(row[k]) if k in as_int else row[k] for k in keys)


def arrange(tables):
    same_keys(tables, TABLES, '39 CSV names')
    expected = full_keys()
    indexed = {}
    for table, rows in tables.items():
        if table in COUNTS:
            require(len(rows) == COUNTS[table], table, len(rows), COUNTS[table])
        entries = {}
        for row in rows:
            key = typed_key(table, row)
            require('' not in key and key not in entries, table, 'missing or duplicated key', key)
            entries[key] = row
        if table in expected:
            same_keys(entries, expected[table], table)
        indexed[table] = entries
    return indexed
