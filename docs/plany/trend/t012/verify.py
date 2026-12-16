"""Offline T-012 decision and ledger from frozen development results."""
from pathlib import Path
import json, csv, io, hashlib, sys
import pandas as pd

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'t011'))
from accept import R50,accept

def read(p):
    return json.loads(p.read_bytes())

def verify():
    base=accept(read(R50/'RESULT.json')['periods'],R50/'S4.parquet',True)
    assert base['passed']==15 and not base['stop']
    audit=read(root/'account_audit/RESULT.json')
    assert audit['candidates_checked']==30 and audit['max_daily_error']<1e-12
    checked={x['candidate']:x for x in audit['candidates']}
    rows=[]
    for n in range(60,70):
        d=root/f'R{n}'
        for file in ('before.md','review.md','after.md'):
            assert (d/file).stat().st_size>100
        results=read(d/'result.json')
        detail=read(d/'detail.json')
        peer=read(root/f'peer/{n}.json')['candidates']
        for k in 'ABC':
            name=f'{n}{k}'
            v=results[name]
            b=peer[name]
            a=detail[name]
            for ext in ('.npz','.parquet'):
                file=d/(name+ext)
                digest=hashlib.sha256(file.read_bytes()).hexdigest()
                assert digest==next(h for path,h in checked[name]['inputs'].items() if Path(path).name==file.name)
            assert v['sha256']==b['sha256']==digest
            assert not b['bootstrap']['positive'] and 'bootstrap' in v['fail']
            q=pd.read_parquet(file)
            assert q.date.min()==pd.Timestamp('2015-01-05') and q.date.max()==pd.Timestamp('2021-12-30')
            assert (q.groupby('date').pos.sum().max()>17+1e-9)==b.get('rejected_cap',False)==('capital' in v['fail'])
            for h in ('h1','h2','full'):
                assert abs(v['metrics'][h]['dr']-b['metrics'][h]['ret_delta'])<1e-10
            m=v['metrics']
            stocks=pd.read_csv(d/f'{name}_stock.csv')
            assert len(stocks)==17 and len(a['months'])==84
            assert abs(sum(z['delta'] for z in a['months'].values())-stocks.delta.sum())<1e-8
            rows.append(dict(id=name,attempt=2802+len(rows),variant=2721+len(rows),
                H1=m['h1']['dr'],H2=m['h2']['dr'],annual_delta=m['full']['dr'],
                next_delta=m['full']['dn'],q3=v['gate']['q3'],q30=v['gate']['q30'],
                equal_exposure=a['equal_exposure']/7,omit_min=a['omit_min'],
                omit_ticker=stocks.loc[stocks.drop_one_pp_year.idxmin(),'ticker'],
                min_year=min(m['omit'+str(y)]['dr'] for y in range(2015,2022)),
                **a['annual_delta'],dd=a['portfolio_dd'],joint=a['joint'],N=a['dsr']['N'],
                fail=','.join(v['fail']),opened=False))
    assert len(checked)==len(rows)==30
    both=[r['id'] for r in rows if min(r['H1'],r['H2'])>0]
    assert both==['62A','62C','68B','69A']
    assert [r['id'] for r in rows if r['fail']=='bootstrap']==['62A']
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    ledger=root/'attempts.csv'
    if '--build' in sys.argv:
        with ledger.open('x') as h:h.write(out.getvalue())
    assert ledger.read_text()==out.getvalue()
    print('PASS 10 rounds, 30 refusals, 4 positive in both halves, frozen 131 at 15/16')
    for r in rows:
        if r['id'] in both:print(r['id'],r['omit_ticker'],r['omit_min'],r['annual_delta'])

if __name__=='__main__':verify()
