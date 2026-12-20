"""One CSV, after its technical START. Distinguish eight mask counts from the two flags."""
from collections import Counter
from decimal import Decimal as D
from datetime import datetime,timezone
import json
import os

from peer605.sample import TEMP,HERE,PINS,read,decode,require,digest,pins
from peer605.matching import PRIMARY,key
from peer605.ratios import sign

STOP='a5d573fe406c66339ff82ed1588c56573da5bed9ecfc26fe96f599c865335e36'
META=dict(bytes=11858,rows=56,sha='913e7dc9b0dce5d45ae1b753ea3e46383e67ee9eedafff12379df163cd74dd80')


def check_pairs(data):
    fields=[f'{axis}_{grid}_{tag}' for axis in ('X','K') for grid in ('B4','B7') for tag in ('n','nmax')]
    require(len(data)==len(set(map(key,data)))==56 and PRIMARY<=set(map(key,data)),'pair inventory')
    marks=Counter()
    disagreements=[]
    worst=D(0)
    for r in data:
        k=key(r)
        main=k in PRIMARY
        marks['primary' if main else 'extra']+=1
        require(all(bool(r[field])==main for field in [*fields,'pass_X','pass_K']),'wrong scope '+repr(k))
        if main:
            for axis in ('X','K'):
                for grid,limit in [('B4',16),('B7',128)]:
                    a,b=[D(r[f'{axis}_{grid}_{tag}']) for tag in ('n','nmax')]
                    require(1<=a<=b<=limit and a==int(a) and b==int(b),'mask count')
        for field in ('X','K','net'):
            x,y,z=[D(r[f]) for f in [field+'_a',field+'_b','delta_'+field]]
            require(all(v.is_finite() for v in (x,y,z)),'nonfinite')
            d=x-y
            error=abs(d-z)
            worst=max(worst,error)
            if error:
                marks[field+'_different_digits']+=1
            if sign(d)!=sign(z):
                marks[field+'_different_sign']+=1
                disagreements.append([*k,field,'delta',str(d),str(z)])
            if main and field!='net':
                gate=r['pass_'+field]
                require(gate in ('PASS','REJECT'),'unknown status '+gate)
                marks[field+'_'+gate]+=1
                if (gate=='PASS')!=(z>0):
                    disagreements.append([*k,field,'gate_delta',gate,str(z)])
                if (gate=='PASS')!=(d>0):
                    disagreements.append([*k,field,'gate_diff',gate,str(d)])
    require(marks['primary']==38 and marks['extra']==18,'sign scope')
    return dict(counts=dict(marks),worst=str(worst),disagreements=disagreements)


def run():
    log=HERE/'pair_diag01.jsonl'
    with log.open('x') as out:
        def emit(event,**kwargs):
            e=dict(utc=datetime.now(timezone.utc).isoformat(),calls=0,event=event,**kwargs)
            out.write(json.dumps(e,sort_keys=True)+'\n')
            out.flush()
            os.fsync(out.fileno())
        names=['sample.py','matching.py','ratios.py','pair_diag.py','test_diagnostic_s605.py']
        code=lambda:{name:digest(read(HERE/name)) for name in names}
        original=code()
        emit('START',code=original,stop=STOP,pins=PINS,files=dict(pairs=META))
        try:
            require(digest(read(HERE/'verify02.jsonl'))==STOP and pins()['pairs']==META,'proof')
            result=check_pairs(decode(read(TEMP/'pairs.csv'),META))
            emit('DIAGNOSIS',**result)
            print(result)
            require(not result['disagreements'] and D(result['worst'])<=D('2e-12'),'unresolved signs')
            require(code()==original,'source drift')
        except BaseException as e:
            emit('ERROR',reason=repr(e)[:500])
            raise
        emit('SUCCESS')
    print(digest(read(log)))


if __name__=='__main__':
    run()
