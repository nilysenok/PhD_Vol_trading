"""Descriptive tables from two verified outputs only. No strategy or sign-mask recomputation."""
from statistics import median
from revision_stats_verify import verified

MARKET = ('C124:REF118-S5 C124:REF118-S6 C124:S5-3 C124:S6-3 '
          'C125:S5-2 C125:S6-3 C126:S5-3 C126:S6-2 '
          'C128:S5-1 C128:LOSS-S5 C128:S6-1 C128:ALL-S6').split()
TICKERS = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()


def describe(k, keys, branch):
    rows = [branch['rows'][key] for key in keys]
    positives = [r for r in rows if r['Y']['total'] > 0]
    if any((r['Y']['total'] > 0) != (r['P']['total'] > 0) for r in rows):
        raise ValueError('incompatible signs')
    print(k, 'size pos onlyY onlyP both neither split++ +- -+ -- 00 +0 0+ -0 0-',
          len(rows), len(positives),
          *(sum(bool(r['Y']['flip']) == y and bool(r['P']['flip']) == p for r in positives)
            for y, p in ((True,False),(False,True),(True,True),(False,False))),
          *(sum(tuple((x>0)-(x<0) for x in r['halves']) == pair for r in rows)
            for pair in ((1,1),(1,-1),(-1,1),(-1,-1),(0,0),(1,0),(0,1),(-1,0),(0,-1))))
    for axis in 'YP':
        vals = [r[axis] for r in rows if r[axis]['neff'] is not None]
        print(axis,len(vals),*(round(median(r[field] for r in vals),4) for field in ('neff','share')))
    for b in ('B7','B4'):
        g = branch['grids'][b]
        print(b, 'n nmax holm bonf_N, counts and minima',
              *[(sum(g['rows'][i][field]*20<=g['L'] for i in keys),
                 min(g['rows'][i][field] for i in keys)) for field in ('n','nmax','holm','bonf_N')])


def tables(data):
    print(data['m'],data['N'],data['min_b_m'],data['min_b_N'],data['differences'])
    for side in 'AB':
        print(side)
        branch = data[side]
        for pair in (False,True):
            for family in ('S5','S6',''):
                keys = [k for k in branch['rows'] if ('~' in k)==pair and family in k]
                describe((pair,family),keys,branch)
        print('B7 maxT <= .05', [k for k,r in branch['grids']['B7']['rows'].items() if r['nmax']*20<=128])
        for key,r in branch['rows'].items():
            if r['Y']['flip'] or r['P']['flip'] or ('~' in key and r['Y']['total']>0):
                print('influence',key,[2015+i for i in r['Y']['flip']],
                      [TICKERS[i] for i in r['P']['flip']],branch['grids']['B7']['rows'][key]['n'])
        for k in MARKET:
            if k not in branch['rows']:
                print(k,'outside F')
                continue
            for key in (k,k+'~REF118-'+k[5:7]):
                r = branch['rows'][key]
                print(key,*(round(100*x,3) for x in [r['Y']['total'],*r['halves']]),
                      [2015+i for i in r['Y']['flip']], [TICKERS[i] for i in r['P']['flip']],
                      *[branch['grids'][g]['rows'][key]['nmax'] for g in ('B7','B4')])


if __name__ == '__main__':
    tables(verified())
