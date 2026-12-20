"""Reconstruct the 20 conditional comparisons from public cell totals only."""
from collections import Counter,defaultdict
from decimal import Decimal as D
from fractions import Fraction as Q
import json

from audit06.aggregate import group,conditional,count
PARTS=('R1','R2')
YEARS={'R1':tuple(map(str,range(2015,2019))),'R2':('2019','2020','2021')}
ORDER=dict(A='A_J A_N A_F A_Q A_R A_2',B='B_Q B_T B_R B_2',C='C_Q C_F C_R C_2')
MANDATORY=set(' '.join(ORDER.values()).split())
LABELS=MANDATORY|set('A_L A_H B_I B_H C_L C_K'.split())
MONEY={'A':['AJ','Q','AR','A2'],'B':['BY','Q','BR','B2'],'C':['Q','CR','C2']}
BASE=dict(A_Q='Q',A_H='Q',A_L='Q',A_R='AR',A_2='A2',B_R='BR',B_2='B2',C_R='CR',C_2='C2')
SIDE=dict(A_J='AJ',A_N='AJ',A_F='AJ',B_Q='Q',B_T='BY',B_H='B',B_I='Q',C_Q='Q',C_F='Q',C_L='Q',C_K='Q',**BASE)
UNIT=Q(float(Q(2000,2001)))
NUMBERS='money fresh exact gross fee rf x'.split()


def labels(r):
    prefix='E_' if r['combined'] else ''
    k=r['label']
    assert k in LABELS and r['required']==(k in MANDATORY)
    assert r['book']==prefix+k and r['control']==prefix+SIDE[k] and r['part'] in PARTS
    conditional(r)


def weights(row):
    m=row['weight']
    if not m:
        return [Q(0)]*10
    a,b=[[Q(x) for x in side] for side in json.loads(row['means'])]
    return [m,*[m*x for x in a+b],*[m*(y-x) for x,y in zip(a,b)]]


def check_cells(row,table,shapes,omitted,names,same):
    prefix='E_' if row['combined'] else ''
    tag=row['label']
    cells=defaultdict(dict)
    for x in table:
        p,y,j,w,i=x['ticker'],str(x['year']),x['j'],x['length'],x['side']
        assert p in names and y in YEARS[row['part']] and i in (0,1) and 1<=j<=5
        assert 0<=w<=(23 if tag=='C_R' else 5) and bool(w)==tag.endswith('_R')
        pair=cells[p,y,x['early'],j,w]
        assert i not in pair and x['n']>0
        pair[i]=x
    masses={}
    for key,pair in cells.items():
        n0,n1=[pair.get(i,{}).get('n',0) for i in (0,1)]
        m=masses[key]=min(n0,n1)
        for i,z in pair.items():
            assert z['mass']==m and Q(z['weight'])*z['n']==m and z['opposite']==(n0 if i else n1)
            for f in NUMBERS:
                mean=Q(z['mean_'+f])
                assert Q(z['sums_'+f])==mean*z['n']*UNIT
                contribution=z['contribution_'+f]
                if m:
                    assert Q(contribution)*row['weight']==m*mean
                else:
                    assert contribution is None
            assert Q(z['sums_money'])-Q(z['sums_rf'])==Q(z['sums_x'])
    assert len(cells)==row['cells'] and sum(m>0 for m in masses.values())==row['common']
    assert sum(masses.values())==row['weight']
    by=group(shapes,'side stage')
    assert len(by)==8
    for i in (0,1):
        for stage in ('before','kept','lost','weighted'):
            joint=stage=='weighted'
            z=by[i,stage]
            assert z['basis']==prefix+(tag[0] if tag in BASE and i else SIDE[tag])
            rows=[u for u in table if u['side']==i and (stage=='before' or bool(u['mass'])==(stage!='lost'))]
            n=count(rows)
            m=count(rows,'mass') if joint else n
            assert z['n']==n and z['mass']==m and z['tickers']==len({r['ticker'] for r in rows})
            if stage!='lost':
                ref=('raw' if stage=='before' else 'matched')+str(i)+'_'
                for k in ('n','tickers','dates'):
                    assert z[k]==row[ref+k]
            for f in NUMBERS:
                nominal=z['nominal_'+f]
                assert (nominal is None)==(m==0)
                if m:
                    num=sum(Q(r['sums_'+f])*(Q(r['weight']) if joint else 1) for r in rows)
                    assert num==Q(nominal)*UNIT*m
                    if joint and f in NUMBERS[:3]:
                        assert Q(json.loads(row['means'])[i][NUMBERS.index(f)])==Q(nominal)
            if m:
                same(z['net'],float(Q(z['nominal_money'])*UNIT))
            else:
                assert z['net'] is None
    # The year and paper are both part of the uncoarsened key.
    for index,family in enumerate((names,YEARS[row['part']])):
        values=[]
        for k in family:
            cut=omitted[k]
            assert cut['weight']==sum(v for key,v in masses.items() if key[index]!=k)
            values.append(weights(cut))
        assert list(map(sum,zip(*values)))==[(len(family)-1)*x for x in weights(row)]


def assess(t,mode,same):
    names={q['t'] for q in t['ticker_year']}
    assert len(names)==17
    keys={(pre+k,p) for pre in ('','E_') for k in LABELS for p in PARTS}
    full=group(t['support'],'book part')
    complete=group(t['complete'],'book part')
    assert set(full)==set(complete)==keys and len(keys)==80
    assert len(t['exclusions'])==1640 and sum(q['required'] for q in full.values())==56
    for name in ('support','exclusions','complete'):
        for r in t[name]:
            labels(r)
    sections={}
    for name in ('cells','shapes','exclusions','attrition'):
        blocks=sections[name]=defaultdict(list)
        for x in t[name]:
            blocks[x['book'],x['part']].append(x)
        assert set(blocks)<=keys
    for key,r in full.items():
        lost=sections['exclusions'][key]
        omitted={x['excluded']:x for x in lost}
        assert len(lost)==len(omitted) and set(omitted)==names|set(YEARS[key[1]])
        check_cells(r,sections['cells'][key],sections['shapes'][key],omitted,names,same)
        for i in (0,1):
            cuts=[q for q in sections['attrition'][key] if q['side']==i]
            assert count(cuts,'total')==r[f'raw{i}_n'] and count(cuts,'common')==r[f'matched{i}_n']
            assert all(q['total']==q['common']+q['excluded'] for q in cuts)
    counts={}
    for name,numbers in [('support',(50,22,8)),('exclusions',(1002,480,158)),('complete',(50,22,8))]:
        freq=Counter((q['sign'],q['fresh'],q['exact']) for q in t[name])
        if mode=='matrix':
            assert all(q['status']=='SUPPORTED' for q in t[name])
            assert freq=={(k,0,0):n for k,n in zip((1,-1,0),numbers)}
        elif mode in ('cash','positive'):
            assert freq=={(None,None,None):len(t[name])}
        counts[name]=dict(supported=sum(q['status']=='SUPPORTED' for q in t[name]),
                   absent=freq[None,None,None],zero=sum(n for (k,_,_),n in freq.items() if k==0),
                   changed=sum(q['agreement'] is False for q in t[name]))
    return counts


def status(values):
    if any(v['status']=='SUPPORTED' and v['sign']<=0 for v in values):
        return 'REJECT'
    if any(v['status']!='SUPPORTED' for v in values):
        return 'INSUFFICIENT'
    if not all(v['agreement'] for v in values):
        return 'UNSTABLE'
    return 'POSITIVE'


def stages(t,same):
    summary=group(t['stage'],'book part')
    assert len(summary)==12
    clock=group(t['clock'],'book part')
    scores=group(t['scores'],'book')
    money=group(t['differences'],'a b part')
    rank=['REJECT','INSUFFICIENT','UNSTABLE','POSITIVE']
    for k in MONEY:
        rows=[]
        for prefix in ('','E_'):
            a=prefix+k
            for p in PARTS:
                s=summary[a,p]
                rows.append(s)
                tests={name:{} for name in ('support','exclusions')}
                for name,block in tests.items():
                    for v in t[name]:
                        label=v['label']
                        omit=v.get('excluded')
                        if label not in ORDER[k].split() or v['part']!=p or v['book']!=prefix+label:
                            continue
                        if omit and omit not in YEARS[p]:
                            continue
                        block[label+('/'+omit if omit else '')]=v
                    base=name=='support'
                    field='' if base else 'year_'
                    assert len(block)==len(ORDER[k].split())*(1 if base else len(YEARS[p]))==s[field+'eligible']
                    assert sum(q['status']=='SUPPORTED' for q in block.values())==s[field+'sufficient']
                    assert s['required' if base else 'years']==status(block.values())
                all_rows={**tests['support'],**tests['exclusions']}
                def listed(field,values):
                    found=list(values)
                    written=s[field].split(',') if s[field] else []
                    assert sorted(written)==sorted(found)
                    return bool(found)
                missed=listed('underpowered',(x for x,q in all_rows.items() if q['status']!='SUPPORTED'))
                unstable=listed('unstable',(x for x,q in all_rows.items() if q['weight'] and not q['agreement']))
                rejected=listed('rejected',(x for x,q in all_rows.items() if q['status']=='SUPPORTED' and q['sign']<=0))
                controls=[prefix+x for x in MONEY[k]]+(['E_REF'] if prefix else [])
                absent={x for x in [a]+controls if not clock[x,p]['n'] or
                        (x!='E_REF' and not clock[x.removeprefix('E_'),p]['n'])}
                listed('no_fills',absent)
                def test(b):
                    v=money[a,b,p]
                    return None if absent&{a,b} else min(v['net'],v['xs'],v['clean'])>0 and v['k']>=0
                failed=listed('failed',(b for b in controls if test(b) is False))
                assert s['primary']==test(controls[0]) and s['control']==controls[0]
                assert s['evening']==(test('E_REF') if prefix else None)
                assert s['money']==(False if failed else None if absent else True)
                day=clock[k,p]
                assert day['n']==s['day_fills']
                assert s['day']==(min(day['net'],day['x'])>0 if day['n'] else None)
                for f in ('net','gross','x','clean','k'):
                    same(s[f],money[a,controls[0],p]['xs' if f=='x' else f])
                score=scores[a,]
                assert sum(score['target_'+f] for f in ('sh','annual','dd','days'))==s['target']
                gates=[score['gate_'+f] for f in ('sh','positive','w5','dd','measure')]
                assert s['reference']==(None if None in gates else sum(gates))
                expected='REJECT' if failed or rejected or s['day'] is False else (
                    'INSUFFICIENT' if absent or missed else 'UNSTABLE' if unstable else 'POSITIVE')
                assert s['decision']==expected
        assert {r['combined_status'] for r in rows}=={min((r['decision'] for r in rows),key=rank.index)}
