import json

from audit_exits200 import SCENARIOS
from audit_reversal import HERE, signed

PIN='ec260469b97f09a2d17c763b5331a7990a88d869e007c2693ef409edb859c36d'


def money(n):
    return f'{n/100:,.2f}'.replace(',',' ').replace('.',',').replace('-','−')


def records():
    rows=list(map(json.loads,signed(HERE/'late348_01.jsonl',PIN).splitlines()))
    assert rows[0]['event']=='START' and rows[1]['event']=='SOURCE' and rows[-1]['event']=='PASS'
    assert all(r['calls']==0 for r in rows) and rows[-1]['books']==55
    for p,digest in rows[0]['code'].items():
        signed(HERE/p,digest)
    runs={(r['key'],r['mode']):r for r in rows if r['event']=='CHECKED'}
    paired={r['key']:r for r in rows if r['event']=='DELAY'}
    assert len(rows)==39 and set(paired)==set('ABC')
    assert set(runs)=={(k,m) for k in paired for m in SCENARIOS}
    return runs,paired,(HERE/'S2_LATE348.md').read_text()


def test_price_split():
    runs,_,text=records()
    for r in runs.values():
        assert min(r['loss'])>0 and not any(r['odd_lot'])
        for i in range(2):
            assert r['hold'][i]-r['new'][i]==r['loss'][i]==sum(r[k][i] for k in ('move','fees','impact'))
    a=runs['A','base']
    assert sum(a['count'])==551 and a['same']==a['count']
    assert all(money(sum(a[k])) in text for k in ('hold','new'))
    for key in ('move','impact','fees','loss'):
        assert '| '+' | '.join(map(money,[*a[key],sum(a[key])]))+' |' in text


def test_table():
    _,pairs,text=records()
    for k,r in pairs.items():
        for group,label in [('all','все'),('clean','без превышений объёма')]:
            data=r[group]
            a,b=data['first'],data['delayed']
            assert a['count']==b['count'] and a['hold']==b['hold']
            x,y=sum(a['new']),sum(b['new'])
            values=[sum(a['hold']),x,y,y-x]
            assert f"| {k}, {label} | {sum(a['count'])} | "+' | '.join(map(money,values))+' |' in text


def test_attrition():
    runs,pairs,text=records()
    for k,r in pairs.items():
        for tag in ('all','clean'):
            d=r[tag]
            for mode,key in [('base','first'),('late','delayed')]:
                own=runs[k,mode]
                m=d[mode]
                for i in (0,1):
                    assert own['clean' if tag=='clean' else 'count'][i]==d[key]['count'][i]+m['excluded'][i]
                    assert m['raw'][i]==own['clean_gain' if tag=='clean' else 'new'][i]
                    assert m['raw'][i]-m['lost'][i]+m['resize'][i]==d[key]['new'][i]
                if k=='A':
                    assert money(d[key]['new'][1]) in text
                    if mode=='base':
                        assert all(money(m[name][1]) in text for name in ('raw','lost','resize'))
