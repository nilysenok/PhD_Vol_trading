"""Two fixed public volume limits, no prices and no model access."""
from datetime import date
from decimal import Decimal
import json
from deposit_check import PIN, read, extract
from cbr_fx import FIRST,LAST,HERE,ROOT,need
from bank_shape import digest,write

DAY=date(2018,12,4)
DOC={'1D':800,'1W':1330}
METHOD='d29844891001dfd8411e4a23e4484d5df17611f976902c7fe1c4690101941fd5'


def compare(rows):
    observed={}
    for d,values in rows:
        if d==DAY:
            v=dict(values)
            term=v['DepoTerm'].strip()
            need(term not in observed,'duplicate term')
            observed[term]=Decimal(v['MaxVolume'])
    return observed==DOC


def run():
    code={n:digest(read(HERE/n)) for n in ('deposit_check.py','deposit_unit.py','DEPOSIT_UNIT.md',
                                            'cbr_fx.py','bank_shape.py')}
    with (HERE/'deposit_unit_01.jsonl').open('x') as out:
        write(out,'START',code=code,pin=PIN,expected=DOC,day=str(DAY))
        try:
            need(code['deposit_check.py']==METHOD,'reader')
            waves=[json.loads(line) for line in read(HERE/'deposit_01.jsonl',PIN).splitlines()]
            need(waves[3]['file']=='all' and waves[2]['event']=='BYTES' and waves[-1]['event']=='PASS','source')
            xml=read(ROOT/'deposit_01/all.xml',waves[2]['sha'])
            full=extract(xml,FIRST,LAST)
            need(len(full)==431,'length')
            same=compare(full)
        except BaseException as e:
            write(out,'STOP',kind=type(e).__name__)
            raise
        write(out,'MATCH' if same else 'MISMATCH',same=same)


if __name__=='__main__':
    run()
