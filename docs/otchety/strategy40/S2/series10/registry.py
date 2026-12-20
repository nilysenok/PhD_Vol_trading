"""One fixed identifier per hypothesis, including all screen contrasts and stresses."""
import csv
import io
import sys
from pathlib import Path
from book import SCENARIOS

FOLDER=Path(__file__).resolve().parent
MAIN=('base','b7','late','joint','b12')
BOOKS='ABCTUVLMN'
BANDS=('support','partial','full','no_beta','no_update')
MODELS=('X','R','I','Q','J','IX','RX','IR','QX','JQ','JX')
CONTRASTS=('AT','BT','CT','LT','MT','NT','AU','BU','CV')


def screen_slots(lags):
    for lag in lags:
        for label in MODELS:
            if lag!=lags[0] and label in ('X','Q','QX'):
                continue
            for metric in ('mse_gain','net'):
                yield ('screen',lag,label,metric)


def requests(n):
    assert n==418
    for role,lag,key,metric in screen_slots(('t','late')):
        yield role,lag,key,metric
        yield role,lag+'_common',key,metric
    for env in SCENARIOS:
        for key in BOOKS:
            yield 'run',env,key,'net'
            yield 'run',env,key,'index'
        for pair in CONTRASTS:
            yield 'run',env,pair,'difference'
        for key in 'ABC':
            pair=key+'T'
            yield 'run',env,pair,'debit'
            yield 'run',env,pair,'exposure'
            if key=='C':
                yield 'run',env,pair,'term'
            if env=='base':
                for block in (10,42):
                    yield 'run',env,pair,'block'+str(block)
            if env in MAIN:
                for target in (key,pair):
                    for mode in ('minus3','minus3stock'):
                        yield 'run',env,target,mode
        for timing in ('t','late'):
            for band in BANDS:
                yield 'run',env,'T_'+timing,band


def rows(n):
    result={}
    for role,condition,key,measure in requests(n):
        uid='.'.join(('S2','10',str(n),'v1',role,condition,key,measure))
        assert uid not in result
        primary=(role=='run' and condition=='base' and key in CONTRASTS[:3] and measure=='difference')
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
