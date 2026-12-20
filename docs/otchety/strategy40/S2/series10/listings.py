"""Per-round views for 419 and later, preserving the original 418 registry."""
import csv
import io
import sys
from .registry import MAIN,MODELS,SCENARIOS

BOOKS419='ABCTUVLMNWXY'
PAIRS419=('AT','BT','CT','LT','MT','NT','AU','CV','AW','BX','CY')
BANDS419=('unpaired','no_update','no_beta','heavy_down','heavy_up','own','other')


def requests(n):
    assert n==419
    for lag in ('t','late'):
        for sample in ('','_common'):
            for key in MODELS:
                for m in ('net','mse_gain'):
                    yield 'screen',lag+sample,key,m
    for env in SCENARIOS:
        for key in BOOKS419:
            yield 'run',env,key,'net'
            yield 'run',env,key,'index'
        for pair in PAIRS419:
            yield 'run',env,pair,'difference'
        for k in 'ABC':
            for m in ('debit','exposure','own_common','over_leader'):
                yield 'run',env,k+'T',m
            if k=='C':
                yield 'run',env,'CT','term'
            if env=='base':
                for block in (10,42):
                    yield 'run',env,k+'T','block'+str(block)
            if env in MAIN:
                for target in (k,k+'T'):
                    for mode in ('minus3','minus3stock'):
                        yield 'run',env,target,mode
        for timing in ('t','late'):
            for band in BANDS419:
                yield 'run',env,'T_'+timing,band


def rows(n):
    result={}
    for role,condition,key,measure in requests(n):
        uid='.'.join(('S2','10',str(n),'v1',role,condition,key,measure))
        assert uid not in result
        primary=(role=='run' and condition=='base' and key in ('AT','BT','CT') and measure=='difference')
        result[uid]=(role,condition,key,measure,'primary' if primary else 'additional')
    assert sum(v[-1]=='primary' for v in result.values())==3
    return result


def sheet(n):
    s=io.StringIO()
    w=csv.writer(s,lineterminator='\n')
    w.writerow(['id','role','environment','target','metric','family'])
    for k,r in rows(n).items():
        w.writerow([k,*r])
    return s.getvalue()


if __name__=='__main__':
    print(sheet(int(sys.argv[1])),end='')
