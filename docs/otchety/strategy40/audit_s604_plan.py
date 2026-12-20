"""Independently count all planned synthetic S6-04 rows and allocation units."""
from audit_s604 import HERE, CASES, KEYS, demand, lines, read

SOURCE = HERE / 'S6/rotation'
FORECAST = 'ed323fef066f99326c77437e6b3788f7656dd866a000e6f2a2b6fc0726054824'
CAP = 2**31
FULL = 17 * 2921 * 144
STD = 17 * 2087 * 54
RK = 17 * 1826
UNIT = 4096
META = 4 * UNIT


def bounds():
    for key in ('index_bars', 'index_days', 'normalized_dividends', 'normalized_raw',
                'original_dividends', 'original_raw', 'rate_adjusted_calendar',
                'rate_adjusted_nominal', 'rate_base_calendar', 'rate_base_nominal'):
        yield 'source//' + key, (STD // 17 if key == 'index_bars' else
                                FULL if key.endswith('_raw') else
                                17 * 2921 if key.endswith('_dividends') else 2921)
    rates = {f'c105_rate_{kind}_{freq}':2921 for kind in ('adjusted', 'base')
             for freq in ('calendar', 'nominal')}
    common = dict(**rates, best5_reduced_days=49657, dni=49657, rate=2921, source_calendar=2921)
    for i, view in enumerate(('original_unmasked_standard', 'original_cut_standard',
                              'normalized_cut_standard', 'normalized_cut_fullraw')):
        # Two possible incoming orders per symbol across the 2015 boundary.
        ranked = 22 * RK + 2 * 17
        trades = 22 * 35479 if not i else ranked
        for k, n in dict(**common, best5_ranking=ranked, best5_selected=34148, events=0,
                         positions=FULL if i == 3 else STD, trades=trades, ledger=2*trades).items():
            yield 'CTRL/' + view + '/' + k, n
    for name in KEYS[1:]:
        sizes = dict(**common, best5_ranking=RK, best5_selected=1553,
                     positions=FULL, ledger=2*RK, orders=RK, trades=RK)
        if name == 'REF':
            sizes.update(crossings=72*35479, decisions=35479, evening=35479, events=35479,
                         source_common=49657, source_native=STD)
        else:
            events = 2*RK if name.startswith('E_') else RK
            sizes.update(campaigns=RK, opportunities=RK, prefix=RK, events=events, decisions=events)
        for k, n in sizes.items():
            yield name + '/primary/' + k, n
    for k, n in dict(effects=12*RK, panels=19*43452, ranks=38*RK, rights=RK, support=192).items():
        yield 'review//' + k, n


def verify():
    events = lines(read(SOURCE/'forecast01.jsonl', FORECAST))
    demand([r['event'] for r in events] == ['START','FORECAST','FORECAST','FIT'], 'forecast status')
    start = events[0]
    demand(start['calls']==0 and start['matrix']==CASES['matrix'] and
           start['limit']==start['reserve']==CAP and start['full']==FULL and start['standard']==STD,
           'scope')
    for key, sha in start['inputs']['local'].items():
        path = {'VECTOR.md':'../balance/VECTOR.md', 'load_s6.py':'../load_s6.py',
                'forecast01.jsonl':'../forecast01.jsonl'}.get(key,key)
        read((SOURCE/path).resolve(),sha)
    expected = dict(bounds())
    demand(len(expected)==433 and sum(expected.values())==190573806,'grid')
    for role, item in zip(('author','independent'), events[1:3]):
        entries = item['entries']
        demand(item['role']==role and len(entries)==item['files']==len(expected)
               and {e['key']:e['rows'] for e in entries}==expected, 'table limits')
        for i, e in enumerate(entries):
            size = e['logical']
            full = (size + UNIT - 1) // UNIT * UNIT + META
            charge = e['charge']
            ref = e['clone']
            demand(0<size and e['full']==full and META<=charge<=full and charge%UNIT==0, 'size')
            if ref is None:
                demand(charge==full, 'ordinary file')
            else:
                demand(0<=ref<i, 'clone source')
                parent = entries[ref]
                if e['key'].endswith('/positions'):
                    demand(parent['key'].endswith('/positions'), 'position blocks')
                else:
                    demand(charge==META and parent['sha']==e['sha'] and parent['logical']==size,
                           'identical bytes')
        extra = 16*1024**2 + 288*1024
        demand(item['service']+item['margin']==extra and
               sum(e['logical'] for e in entries)==item['logical'] and
               sum(e['clone'] is not None for e in entries)==item['clones'] and
               sum(expected.values())==item['rows'] and
               sum(e['charge'] for e in entries)+extra==item['reserved']<=CAP and
               sum(e['full'] for e in entries)+extra==item['without_clone']>CAP,'budget')
        print(role,item['rows'],item['reserved'],CAP-item['reserved'],item['without_clone'])
    return events


if __name__ == '__main__':
    verify()
