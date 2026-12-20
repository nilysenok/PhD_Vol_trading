from audit_opening506 import HERE, read, lines, RECEIPT
from math import fsum


def number(x):
    return f'{x:.2f}'.replace('.',',').replace('-','−')


def test_report():
    name=HERE/'opening506_01.jsonl'
    records=lines(read(name,'24f70bdee1dcf1cc50a6ba9dc0910964862e6d6f5d6c390ccf00ec5b37f6c7e9'))
    assert records[0]['event']=='START' and records[1]['receipt']==RECEIPT
    assert records[-1]['event']=='PASS' and not any(r['calls'] for r in records)
    paths={(r['book'],r['part']):r for r in records if r['event']=='PATH'}
    assert len(paths)==48 and sum(r['n'] for r in paths.values())==76410
    assert all(not r['censored'] and abs(r['bp']['gross']-r['bp']['holding'])<2e-12
               for r in paths.values())
    text=(HERE/'S506_PAIR_REVIEW.md').read_text()
    for k in 'ABC':
        rows=[]
        for p,dates in [('R1','2015–2018'),('R2','2019–2021')]:
            x=paths[k,p]
            rows.append(x)
            vals=[str(x['n']),str(x['strict'])]
            for key in ('gap','after_open','before','holding','net'):
                assert abs(paths['E_'+k,p]['bp'][key]-x['bp'][key])<2e-12
                vals.append(number(x['bp'][key]))
            assert f'| {k}, {dates} | '+' | '.join(vals)+' |' in text
        for key in ('before','holding','net'):
            value=fsum(x['n']*x['bp'][key] for x in rows)/sum(x['n'] for x in rows)
            assert number(value) in text and value*(1 if key=='before' else -1 if key=='net' else value)>0
