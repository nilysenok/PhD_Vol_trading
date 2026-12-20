"""Audit rounded tables and material identities on the approved S505 aggregates only."""
from collections import Counter
import json
import os
from decimal import Decimal as D
from pathlib import Path
import shutil
import sys
from aggregate import HERE,S5,TEMP,group,load,read,digest
from printed import scan,Verify
from paths import code


REVIEW='b1a3bc29570752eab17e4c8eba36e4bd62f61ee7c9a85584ae3c94942dbf5d59'
DETAIL='3b8540dc3875db767c3e82a95d5460b6d359b06d69c1fceebf02476c225275b9'
PUB='1e5e04d367e5ef1014786972cbf4b41abc505ef2ff57ed8e8f5d30cc14e24104'
ACT='1b42f6564a7a8316050a18a98907908273b0ab74ba6748f362ee79fdb2472316'
DOCS={'REPORT.md':'dab8ab4f336961c4945b3a45fe6cb2bc7b635ed7b32a6be544543fccc220a171',
      'PATH.md':'0b35b0406d40c26ebd9aa44029f45b0b1fc164a5c4a559df428d8e60b9feafa5'}


def report(t):
    states=group(t['states'],'book state part')
    support=group(t['support'],'book part')
    delta=group(t['differences'],'a b part')
    scores=group(t['scores'],'book')
    for k,j in [('A','X'),('B','Y'),('C','X'),('C','Y')]:
        u,v=(states[k,j,p] for p in ('R1','R2'))
        n=u['n']+v['n']
        def pair(field):return (u[field]+v[field])*100
        yield [n,pair('gross')*D(1700)*2001/2000/n,pair('gross'),pair('fee'),u['net']*100,v['net']*100,pair('net')]
    for k in ('A','A_O','B','B_O','C_M','C_L'):
        a,b=(support[k,p] for p in ('R1','R2'))
        yield [a['weight'],b['weight'],a['contrast']*10000,b['contrast']*10000]
    for k,j in [('A','MA'),('B','MB'),('C','M'),('A','N'),('B','N'),('C','N'),('E_C','E_N'),('E_C','E_REF')]:
        q=delta[k,j,'R']
        yield [q[f]*(-100 if f=='fee' else 100) for f in ('gross','fee','net','xs','k')]
    for k in ('A','B','C','E_A','E_B','E_C','E_REF'):
        q=scores[k,]
        def hits(prefix):return sum(val for name,val in q.items() if name.startswith(prefix))
        yield [q[f] for f in ('sh','annual','dd','days','w5')]+[str(hits('gate_'))+'/5',str(hits('target_'))+'/4']


def path(t):
    funnel=group(t['funnel'],'book state part')
    support=group(t['support'],'book part')
    slices=group(t['slices'],'book group label')
    for p in ('R1','R2'):
        q=[sum(r['chosen'] for r in t['windows'] if r['part']==p and r['t']==h) for h in range(5,11)]
        yield q+[sum(q)]
    for j in ('X','Y'):
        for p in ('R1','R2'):
            q=funnel['M',j,p]
            yield [q['n'],q['incomplete'],q['accepted'],q['accepted']-q['filled'],q['filled']]
    for k in ('A','B','C_M'):
        for p in ('R1','R2'):
            q=support[k,p]
            yield [(q[f+'1']-q[f+'0'])*(10000 if f=='lag' else 1)
                   for f in ('initial','old','new','first_range','repeat_range','lag','bars')]
    for j in ('X','Y'):
        for p in ('R1','R2'):
            q=support['C_'+j+j,p]
            yield [q['raw'+str(z)+'_n'] for z in range(4)]+[q['weight']]
    for y in range(2015,2022):
        def net(k):return slices[k,'year',str(y)]['net']
        yield [(net(k)-net('N'))*100 for k in 'ABC']


def verify_rows(rows,expected):
    check=Verify()
    assert len(rows)==len(expected)
    for row,values in zip(rows,expected):
        check([s.replace(' ','') for s in row[1:]],values)
    return check.n


def evidence(t):
    fields='initial old new first_range repeat_range lag bars'.split()
    four=[r for r in t['support'] if r['sides']==4]
    assert len(four)==8 and all(r['label'] in ('C_XX','C_YY') for r in four)
    for r in four:
        assert r['weight']==r['common']==0 and r['status']=='INSUFFICIENT'
        assert all(r[f] is None for f in 'means contrasts prefix within contrast sign fresh exact agreement'.split())
        for j in range(4):
            assert r['raw%d_n'%j]>0 and all(r['matched%d_'%j+x]==0 for x in ('n','dates','tickers'))
            for field in fields:
                name=field+str(j)
                if j<2:
                    assert r[name] is None
                else:
                    assert name not in r
    for table,n,eligible,empty in [('support',88,42,30),('exclusions',1804,846,618)]:
        rows=t[table]
        assert len(rows)==n and sum(r['status']=='SUPPORTED' for r in rows)==eligible
        assert sum(r['weight']==0 for r in rows)==empty
        assert all(r['agreement'] is True if r['weight'] else r['agreement'] is None for r in rows)
    assert Counter((r['status'],r['sign']) for r in t['support'] if r['required'])=={
        ('SUPPORTED',1):18,('SUPPORTED',-1):6,('INSUFFICIENT',None):14,('INSUFFICIENT',1):2}
    assert all(r['combined']==r['alone'] for r in t['composition'])
    a=group(t['ticker_year'],'book year t')
    changed={}
    pairs=set((y,k) for name,y,k in a if name=='C')
    assert len(pairs)==119
    for y,k in sorted(pairs):
        def difference(field):
            def delta(b,c):
                return a[b,y,k][field]-a[c,y,k][field]
            return delta('E_C','E_N')-delta('C','N')
        for field in 'buy sell gn gi b dv fee net'.split():
            assert abs(difference(field))<D('2e-12')
        assert abs(difference('rf')+difference('xs'))<D('2e-12')
        if abs(difference('rf'))>D('2e-12'):
            changed[y,k]=difference('rf')*100
    assert set(changed)=={('2015','MTLR'),('2016','MTLR')}
    check=Verify()
    check(['−0,0030202465','−0,0031813263'],list(changed.values()))
    q=group(t['differences'],'a b part')
    assert abs(sum(changed.values())+100*(q['E_C','E_N','R']['xs']-q['C','N','R']['xs']))<D('2e-12')
    for r in t['stage']:
        assert not r['money'] and not r['day'] and not r['reference'] and not r['target']
    assert len(t['stage'])==12
    return dict(pairs=len(pairs),rf_pp=[str(x) for x in changed.values()],empty_four=len(four),groups=1892)


def main():
    dst=HERE/'narrative_R_01.jsonl'
    with dst.open('x') as out:
        def log(event,**fields):
            print(json.dumps(dict(event=event,calls=0,**fields),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        module=digest(Path(__file__).read_bytes())
        log('START',module=module,review=REVIEW,detail=DETAIL,pub=PUB,docs=DOCS,count=ACT,N=20888)
        try:
            assert shutil.disk_usage(TEMP).free>1025*2**20
            h,r=map(json.loads,read(HERE/'review01.jsonl',REVIEW).splitlines())
            a,b,c=map(json.loads,read(HERE/'detail_R_01.jsonl',DETAIL).splitlines())
            read(HERE/'printed.py','20040b8d3ebe078224d46cde4c8b5abf81ab62fa4ba94215707d1fff769b8cdd')
            assert h['event']==a['event']=='START' and r['event']==c['event']=='SUCCESS'
            assert a['mode']==b['mode']=='R' and b['event']=='DOCUMENT' and a['code']==code()
            assert a['module']==digest((HERE/'detail.py').read_bytes())
            assert h['sha']==PUB and h['count']==ACT and all(x['calls']==0 for x in (h,r,a,b,c))
            docs={k:read(S5/'report05'/k,v).decode() for k,v in DOCS.items()}
            t=load('R',PUB)
            assert len(t)==35 and sum(map(len,t.values()))==43366
            checks=evidence(t)
            for name,blocks,f in [('REPORT.md',[4,6,8,7],report),('PATH.md',[2,4,6,4,7],path)]:
                tables=scan(docs[name])
                assert [len(table) for table in tables]==blocks
                rows=[row for table in tables for row in table]
                checks[name]=dict(numbers=verify_rows(rows,list(f(t))),tables=len(tables),rows=len(rows))
            assert module==digest(Path(__file__).read_bytes()) and a['code']==code()
            for k,v in DOCS.items():
                read(S5/'report05'/k,v)
        except BaseException as e:
            log('ERROR',reason=repr(e)[:250])
            raise
        log('SUCCESS',**checks)
    print(digest(dst.read_bytes()),checks)


if __name__=='__main__':
    if not __debug__ or sys.argv[1:]!=['R','01']:
        raise ValueError('enable assertions, one approved R 01 receipt')
    main()
