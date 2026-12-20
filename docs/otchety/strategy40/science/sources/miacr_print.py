"""После STOP. Все три колонки девяти дневных ставок, без подстановки."""
from miacr_check import HERE,ROOT,read,write,digest,table,FIRST,END,PRINTED,date,RECEIPT,json,need
STOP='6576067631f0dfdf4f3ff74347210bf8f83ea8774967efd7af7782687a406174'
ALL='22edfb0b392fd7a74e3c97e68dd0fcf35acee1f0445e15bcf505b2ee74fef0aa'


def run():
    with (HERE/'miacr_print_01.jsonl').open('x') as out:
        write(out,'START',source=ALL,prior=STOP,code=digest(read(HERE/'miacr_print.py')),
              dates=list(PRINTED),columns=[3,4,7],tenor='d1')
        try:
            last=json.loads(read(HERE/'miacr_check_01.jsonl',STOP).splitlines()[-1])
            need(last['event']=='STOP' and last['reason']=='printed 2018-12-29','stop')
            receipt=read(HERE/'miacr_01.jsonl',RECEIPT)
            need(json.loads(receipt.splitlines()[2])['sha']==ALL,'receipt')
            rows=table(read(ROOT/'miacr_01/all.xml',ALL),FIRST,END)
            for d,vals in PRINTED.items():
                m=[rows[date.fromisoformat(d),k][0] for k in (3,4,7)]
                write(out,'PRINT',date=d,bulletin_bp=vals,
                      xml_bp=[str(v*100) if v is not None else None for v in m])
        except BaseException as e:
            write(out,'STOP',kind=type(e).__name__)
            raise
        write(out,'COMPARED',cells=9)


if __name__=='__main__':
    run()
