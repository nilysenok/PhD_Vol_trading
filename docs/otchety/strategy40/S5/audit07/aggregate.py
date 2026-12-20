"""Verify the synthetic cohort in cash, positive, matrix order. No market data or trade calls."""
from decimal import Decimal as D
from fractions import Fraction
from datetime import datetime,timezone
from itertools import product
import json
import os
import signal
import shutil
import sys
import time

from audit06.aggregate import edges,FLOOR,group
from audit07.calendar_check import outcomes,DAYS
from audit07.files import HERE,S5,TEMP,INPUT,FIX,METHOD,B,load,pin,read,digest
from audit07.groups import assess,stages
from audit07.margins import book_pairs,upper,sleeves
FAMILY={'A':'AJ','B':'BY','C':'Q'}
SCALE=10**12


def masks(t,slices,same,n=None):
    raw=group(t['maxT'],'book masks')
    rows=group(t['adjustment'],'book masks')
    assert set(raw)==set(rows)=={(k,x) for k in FAMILY for x in (128,16)}
    annual={}
    counts=None
    for a,b in FAMILY.items():
        slots=[[slices[k,'year',str(y)] for y in range(2015,2022)] for k in (a,b)]
        for side in slots:
            lengths=[q['dates'] for q in side]
            if not counts:
                counts=lengths
            assert counts==lengths and min(counts)>0
        annual[a]=[round(SCALE*(float(l['net'])-float(r['net']))) for l,r in zip(*slots)]
    for cnt,width in [(128,7),(16,4)]:
        def stat(book,bits):
            signed=[x*bits[i if width==7 else i//2] for i,x in enumerate(annual[book])]
            return min(Fraction(sum(signed[:4]),sum(counts[:4])),Fraction(sum(signed[4:]),sum(counts[4:])))
        samples=[{a:stat(a,s) for a in FAMILY} for s in product((1,-1),repeat=width)]
        assert len(samples)==cnt
        values=[]
        for a in FAMILY:
            observed=samples[0][a]
            q=rows[a,cnt]
            m=raw[a,cnt]
            same(q['observed'],float(observed/SCALE))
            assert q['observed']==m['observed']
            own=sum(r[a]>=observed for r in samples)
            top=sum(max(r.values())>=observed for r in samples)
            assert own==m['n']==q['n'] and top==m['nmax']==q['nmax']
            assert q['raw']*cnt==own and q['maxT']*cnt==top
            values.append((own,a))
            if n is None:
                assert q['N'] is q['search'] is q['binary'] is m['attempts'] is m['guard'] is None
            else:
                assert q['N']==n==m['attempts'] and q['search']*cnt==min(cnt,n*own)==m['guard']*cnt
                assert 2**(q['binary']-1)<20*n<=2**q['binary']
        high=0
        for j,(num,a) in enumerate(sorted(values)):
            high=min(cnt,max(high,(3-j)*num))
            assert rows[a,cnt]['holm']==raw[a,cnt]['holm']==D(high)/cnt


def compare(t,mode):
    maxdiff=D(0)
    checks=0
    def same(a,b):
        nonlocal maxdiff,checks
        delta=abs(D(a)-D(b))
        assert delta<D('2e-12'),(a,b,delta)
        maxdiff=max(delta,maxdiff)
        checks+=1
    n_edges=edges(t,mode)
    scores={q['book']:q for q in t['scores']}
    assert list(scores)==['REF118','E_REF',*DAYS,*['E_'+k for k in DAYS]]
    clock=group(t['clock'],'book part')
    s=group(t['slices'],'book group label')
    for k,q in scores.items():
        w=s[k,'total','R']
        assert w['buy']==q['trades'] and w['observations']==17*w['dates']
        assert q['gate_sh']==(q['sh']>=D('1.5')) and q['gate_w5']==(q['w5']>=D('0.7'))
        assert q['gate_positive']==all(q['sh_'+str(y)]>0 for y in range(2015,2022))
        for f,threshold in FLOOR.items():
            assert (q[f]>=threshold)==q['target_'+f]
        if k!='REF118':
            rivals=[z for p,z in scores.items() if z['family']==q['family'] and p!=k]
            above={z['book'] for z in rivals if all(z[f]>=q[f] for f in FLOOR) and any(z[f]>q[f] for f in FLOOR)}
            assert len(above)==q['dominated'] and above==set(filter(None,q['superior'].split(',')))
        for key in ('year','month','quarter','t','part','regime','vol','liq','sync','losses'):
            z=[e for (a,b,_),e in s.items() if (a,b)==(k,key)]
            for f in ('net','gn','gi','b','dv','rf','xs','fee','u'):
                same(sum(e[f] for e in z),w[f])
        for r in ('R1','R2'):
            v=clock[k,r]
            item=s[k,'part',r]
            same(v['k'],v['entry_net']-v['entry_out'])
            same(v['reduced'],v['net']-v['financial_out'])
            same(v['clean'],v['net']-v['forced']-v['open_day'])
            same(v['x'],item['xs'])
            same(v['net'],item['net'])
            same(v['net']-v['funding'],v['x'])
        same(sum(clock[k,r]['k']-clock[k,r]['reduced'] for r in ('R1','R2')),0)
        same(w['fee'],w['u']*D('0.0005'))
        same(w['net'],w['gn']+w['gi']+w['b']+w['dv']-w['fee'])
        for year in range(2015,2022):
            rows=[u for u in t['ticker_year'] if u['book']==k and u['year']==str(year)]
            assert len({u['t'] for u in rows})==len(rows)==17
            for f in ('net','xs','fee'):
                same(sum(u[f] for u in rows),s[k,'year',str(year)][f])
        if k.startswith('E_') and k!='E_REF':
            day=k[2:]
            same(sum(e['net'] for e in t['composition'] if e['book']==day and e['section']=='base'),
                 w['net']-s['E_REF','total','R']['net']-s[day,'total','R']['net'])
    outcomes(t,same,s,clock)
    assert len(t['differences'])==186
    for item in t['differences']:
        a,b,r=item['a'],item['b'],item['part']
        for field in ('net','x','k','clean','fee','reduced'):
            same(item['xs' if field=='x' else field],sum(clock[a,p][field]-clock[b,p][field] for p in
                 (('R1','R2') if r=='R' else (r,))))
        group_name='total' if r=='R' else 'part'
        left,right=[s[i,group_name,r] for i in (a,b)]
        def change(k):
            return left[k]-right[k]
        for field in ('gn','gi','dv','u','rf','exp','forced','open_day'):
            same(item[field],change(field))
        same(item['gross'],sum(change(k) for k in ('gn','gi','b','dv')))
        same(item['gross']-item['fee'],item['net'])
        same(item['net']-item['rf'],item['xs'])
        same(item['entry_net']-item['transfer'],item['net'])
        shifts=[q for q in t['moves'] if (q['a'],q['b'])==(a,b) and (r=='R' or q['part']==r)]
        same(sum(q['net'] for q in shifts),item['entry_net'])
        if r=='R':
            same(sum(u['net'] for u in t['moves'] if (u['a'],u['b'])==(a,b)),item['net'])
    masks(t,s,same)
    strata=assess(t,mode,same)
    stages(t,same)
    book_pairs(t,same)
    upper(t,same)
    sleeves(t,same)
    return dict(rows=sum(map(len,t.values())),tables=len(t),max_diff=str(maxdiff),checks=checks,
                signs=strata,masks=6,comparisons=186,levels=len(t['cells']),edges=n_edges,
                margins=len(t['exchange']),upper=len(t['targets']))


def sources():
    paths=['audit07/'+name for name in ('aggregate.py','calendar_check.py','files.py','groups.py',
           'margins.py','test_audit_s507.py','test_groups_s507.py','SYNTHETIC.md')]
    paths.append('audit06/aggregate.py')
    return {s:digest((S5/s).read_bytes()) for s in paths}


def emit(f,event,**values):
    row=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**values)
    print(json.dumps(row,sort_keys=True,allow_nan=False),file=f,flush=True)
    os.fsync(f.fileno())


def run(version,sha):
    if not __debug__ or version!='01' or TEMP.resolve()!=TEMP or sha!=pin(sources()):
        raise ValueError('scope or method')
    started=time.monotonic()
    path=HERE/'synthetic01.jsonl'
    with path.open('x') as out:
        emit(out,'START',modules=sources(),method=sha,publications=FIX,studies=INPUT,release=METHOD)
        try:
            previous=0
            for mode,proof in FIX.items():
                assert shutil.disk_usage(TEMP).free>(9*1024+256+64)*B
                tables,previous=load(mode,proof,previous)
                result=compare(tables,mode)
                emit(out,'PAIR',mode=mode,**result)
                print(mode,result,flush=True)
            assert previous==1695744 and previous+8568832==10264576 and pin(sources())==sha
            assert out.tell()<32768
        except BaseException as e:
            emit(out,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
            raise
        emit(out,'SUCCESS',files=132,used=previous,total=previous+8568832,seconds=time.monotonic()-started)
    print(digest(path.read_bytes()))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])
