"""Audit exact D including the distinction between absent joint mass and a zero."""
from collections import Counter
from decimal import Decimal as D
from fractions import Fraction
from peer605.sample import ORDER,require,run


def sign(v):
    return int(v>0)-int(v<0)


def truth(s):
    require(s in ('True','False'),'boolean')
    return s=='True'


def ratio(r,k):
    raw=r[k+'_ratio']
    if not int(r['weight']):
        require(not raw and not r[k] and not r[k+'_sign'],'unsupported zero')
        return
    q=Fraction(raw)
    require(q.denominator>0 and sign(q)==int(r[k+'_sign']) and float(q)==float(r[k]),'ratio '+k)
    return sign(q)


def exact(t):
    rows=t['sensitivity']
    require(len(rows)==301 and len({(q['a'],q['b'],q['part'],q['skip']) for q in rows})==301,
            'conditional comparisons')
    answered=stable=positive=zero=0
    counts=Counter()
    for q in rows:
        key=q['a'],q['b'],q['part']
        require(key in ORDER,'unexpected pair')
        counts[key]+=1
        signs=[ratio(q,f) for f in ('original','fresh','exact')]
        if signs[0] is not None:
            answered+=1
            zero+=int(signs[0]==0)
            positive+=int(signs[0]>0)
            stable+=int(len(set(signs))==1)
            require(truth(q['stable'])==(len(set(signs))==1) and
                    truth(q['prefix'])==(signs[0]!=signs[1]) and
                    truth(q['within'])==(signs[1]!=signs[2]),'sign diagnostics')
    require(all(counts[k]==(22 if k[2]=='R1' else 21) for k in ORDER),'omission count')
    return dict(answered=answered,zero=zero,positive=positive,stable=stable)


def layout(t):
    result=exact(t)
    for k,fields in {'support':'center control group mandatory status','orientation':'side stage orientation',
                     'state':'path state','scores':'p view','days':'field','trades':'field',
                     'sensitivity':'skip','pairs':'a b','omissions':'axis','signals':'field',
                     'composition':'group','masks':'grid','causes':'group','P':'part field'}.items():
        for field in fields.split():
            print(k,field,sorted({r[field] for r in t[k]})[:35])
    print('mandatory',Counter((r['group'],r['status']) for r in t['support'] if truth(r['mandatory'])))
    print('order',[(r['i'],r['p']) for r in t['ticker_year'] if r['year']=='2015' and r['t']=='AFLT'])
    for k in ['orientation','support','composition','P','duration','drawdown','hours','S','loss_counts']:
        for q in t[k][:32 if k=='orientation' else 12 if k=='support' else 3]:
            if k=='orientation' and not q['mass'] and q['orientation']!='all':
                continue
            print(k,' '.join(q.values()))
    print(result)
    return result


if __name__=='__main__':
    run('ratios01',layout,['ratios.py','schema01.jsonl'])
