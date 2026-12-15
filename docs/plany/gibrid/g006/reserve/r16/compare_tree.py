"""Compare only two already registered R16-B correction outputs."""
import csv
import gzip
import json
from pathlib import Path
from io16 import digest

HERE=Path(__file__).resolve().parent
FILES=('R16_NAME_WITHIN_FIX','R16_EARLY_LEDGER_R1')


def compare():
    report=[]
    for name in FILES:
        a=HERE/'out'/(name+'.csv.gz')
        b=HERE/'out_fast'/(name+'.csv.gz')
        if not a.is_file() or not b.is_file():
            return dict(status='pending',reason='one registered calculation not finished')
        with gzip.open(a,'rt',newline='') as f:old=list(csv.DictReader(f))
        with gzip.open(b,'rt',newline='') as f:new=list(csv.DictReader(f))
        if old!=new:
            raise ArithmeticError('different exact registered fields: '+name)
        sha_a,sha_b=digest(a),digest(b)
        if sha_a!=sha_b:
            raise ArithmeticError('different deterministic compressed encoding: '+name)
        report.append(dict(file=name+'.csv.gz',rows=len(old),sha256=sha_a,exact=1))
    return dict(status='pass',files=report,new_attempts=0,full_openings=0,test2019_openings=0)


if __name__=='__main__':
    result=compare()
    target=HERE/'R16_B_FAST_COMPARISON.json.gz'
    with gzip.open(target,'xb') as f:f.write(json.dumps(result,indent=2).encode())
    print(result['status'])
