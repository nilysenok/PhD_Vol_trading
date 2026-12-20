"""Third joint review. Only the eleven approved S5 aggregate files and the S5 peer note."""
from decimal import Decimal as D
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import sys

HERE=Path(__file__).resolve().parent
S5=HERE.parent
TEMP=S5.parents[3]/'data/run/strategy40/S5'
PINS={'04':'15c8fb009ee89019dcc5ea14209c516deb89de6f24b0d1bcb5b9b6ca6f632124',
      '05':'1e5e04d367e5ef1014786972cbf4b41abc505ef2ff57ed8e8f5d30cc14e24104'}
PEER='f5c4c64c5cdd63ed7359cda3b48c06ce7305fb06485d12c2bbc4bce7f74a564a'
ALLOWED='scores slices clock differences tail'.split()
CONTROL={'04':{'A':'AT','B':'BI','C':'CX'},'05':{'A':'MA','B':'MB','C':'M'}}
NUMBER={'04':20796,'05':20888}
NOMINAL=D(2000)/2001
PART=('R1','R2')
RATIO=17*10000/NOMINAL


def digest(blob):
    return sha256(blob).hexdigest()


def read(path,pin):
    assert path.is_file() and path.resolve(strict=True)==path and path.stat().st_nlink==1
    raw=path.read_bytes()
    assert digest(raw)==pin
    return raw


def decode(raw):
    return json.loads(raw,parse_float=D)


def source(v):
    assert v in PINS
    base=S5/('report'+v)
    key='published5'+v+'_R_01'
    start,end=map(decode,read(base/(key+'.jsonl'),PINS[v]).splitlines())
    assert start['event']=='START' and end['event']=='SUCCESS' and start['calls']==end['calls']==0
    assert start['scope']['mode']=='R' and start['scope']['N']==NUMBER[v]
    assert end['graph']=='AGREE'
    frames={}
    meta={}
    for k in ALLOWED+(['states'] if v=='05' else []):
        f=end['files'][k]
        raw=read(base/key/(k+'.jsonl'),f['sha'])
        header,*chunks=map(decode,raw.splitlines())
        columns=header['columns']
        assert len(columns)==len(set(columns)) and len(raw)==f['bytes']
        assert all(1<=len(c)<=max(16,math.ceil(header['rows']/499)) for c in chunks)
        assert all(len(r)==len(columns) for c in chunks for r in c)
        frames[k]=[dict(zip(columns,r)) for c in chunks for r in c]
        assert len(frames[k])==header['rows']==f['rows']
        meta[k]=(f['sha'],f['rows'])
    return frames,meta


def group(items,keys):
    d={tuple(z[k] for k in keys.split()):z for z in items}
    assert len(d)==len(items)
    return d


def pct(z):
    return 100*z


def summary(v,t):
    s=group(t['slices'],'book group label')
    clk=group(t['clock'],'book part')
    tail=group(t['tail'],'book top')
    score=group(t['scores'],'book')
    diff=group(t['differences'],'a b part')
    assert len(score)==26 and len(clk)==52 and len(tail)==78
    n=0
    err=D(0)

    def verify(x,y):
        nonlocal n,err
        delta=abs(x-y)
        assert delta<D('2e-12'),(v,x,y)
        n+=1
        err=max(err,delta)

    def gross(r):
        return r['b']+r['gi']+r['gn']+r['dv']

    def book(k):
        q=score[k,]
        a=s[k,'total','R']
        assert a['dates']==1765 and a['buy']==q['trades']
        verify(gross(a)-a['fee'],a['net'])
        verify(a['net']-a['rf'],a['xs'])
        for p in (1,5,10):
            z=tail[k,p]
            verify(z['left']+z['removed'],a['net'])
        for f,l in [('net','net'),('x','xs'),('funding','rf'),('fee','fee')]:
            verify(sum(clk[k,p][f] for p in PART),a[l])
        verify(sum(clk[k,p]['k'] for p in PART),tail[k,5]['left'])
        out={f:q[f] for f in ('sh','annual','dd','days','w5','exposure','trades')}
        out.update({f:pct(a[f]) for f in ('b','gn','gi','dv','net','fee','rf','xs')})
        out.update(gross=pct(gross(a)),k=pct(tail[k,5]['left']),active=a['active'],
                   goals=sum(q[u] for u in q if u.startswith('target_')),
                   primary=(None if any(q[u] is None for u in q if u.startswith('gate_'))
                            else sum(q[u] for u in q if u.startswith('gate_'))))
        for f,m in [('t',17),('year',7),('quarter',28),('month',84)]:
            parts=[e for (a0,g,_),e in s.items() if a0==k and g==f]
            assert len(parts)==m
            verify(sum(e['net'] for e in parts),a['net'])
            out['wins_'+f]=sum(e['net']>0 for e in parts)
        if k not in ('REF118','E_REF') and not k.startswith('E_'):
            assert a['buy']>=a['sell']>0
            out.update(sold=a['sell'],unit=gross(a)*RATIO/a['buy'],cost=a['fee']*RATIO/a['buy'],
                       required=(a['fee']+a['rf'])*RATIO/a['buy'])
        return out

    books={k:book(k) for k, in score}
    comparison={}
    for (a,b,p),item in diff.items():
        g='part' if p in PART else 'total'
        x,y=s[a,g,p],s[b,g,p]
        for field in ('net','fee','xs','rf'):
            verify(x[field]-y[field],item[field])
        verify(gross(x)-gross(y),item['gross'])
        verify(sum(clk[a,r]['k']-clk[b,r]['k'] for r in (PART if p=='R' else (p,))),item['k'])
    for k,b in CONTROL[v].items():
        e='E_'+k
        changes={}
        for label,a,c in [('wide',k,b),('evening',e,'E_REF')]:
            changes[label]={p:{f:pct(diff[a,c,p][f]) for f in ('gross','net','fee','rf','xs','k')}
                            for p in ('R1','R2','R')}
        for l in ('b','gi','gn','dv','fee','net'):
            verify((books[e][l]-books['E_REF'][l])/100,books[k][l]/100)
        changes['control']=b
        changes['avoided']=books[b]['trades']-books[k]['trades']
        changes['policy']={str(top):pct(tail[e,top]['removed']-tail['E_REF',top]['removed']
                                       -tail[k,top]['removed']) for top in (1,5,10)}
        verify((changes['evening']['R']['k']+changes['policy']['5'])/100,books[k]['k']/100)
        changes['wins']={}
        for g in ('year','t','month','quarter'):
            z=[r for a,f,r in s if f==g and a==k]
            changes['wins'][g]=[sum(fn(s[k,g,r])>fn(s[b,g,r]) for r in z)
                                for fn in (gross,lambda q:q['net'])]
        comparison[k]=changes
    extra={}
    if v=='05':
        states=group(t['states'],'book state part')
        for k in 'ABC':
            extra[k]={}
            for p in PART:
                a,b=(states[k,j,p] for j in ('X','Y'))
                for f in ('net','fee','gross'):
                    verify(a[f]+b[f],diff[k,'N',p][f])
                extra[k][p]=dict(n=[a['n'],b['n']],net=[pct(a['net']),pct(b['net'])],
                                 gross=[pct(a['gross']),pct(b['gross'])])
    return dict(books=books,comparison=comparison,retry=extra,checks=n,err=err)


def endpoint():
    return dict(pins=PINS,peer=PEER,allowed=ALLOWED,extra05='states',code=digest(Path(__file__).read_bytes()),
                N=20888,counters=[9691,11197])


def run():
    assert sys.argv[1:]==['01'] and __debug__
    dst=HERE/'joint05_01.jsonl'
    with dst.open('x') as out:
        def log(event,**fields):
            print(json.dumps(dict(event=event,calls=0,**fields),default=str,sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        start=endpoint()
        log('START',**start)
        try:
            assert shutil.disk_usage(TEMP).free>1025*2**20
            peer=read(S5/'peer04/RESULT.md',PEER).decode()
            assert peer
            results={}
            meta={}
            for v in PINS:
                t,meta[v]=source(v)
                results[v]=summary(v,t)
            assert sum(map(len,meta.values()))==11
            assert start==endpoint()
        except BaseException as ex:
            log('ERROR',reason=repr(ex)[:250])
            raise
        for v in PINS:
            log('REVIEW',v=v,metadata=meta[v],**results[v])
        log('SUCCESS',files=11,peer_lines=len(peer.splitlines()),checks=sum(r['checks'] for r in results.values()),
            error=max(r['err'] for r in results.values()))
    print(digest(dst.read_bytes()))


if __name__=='__main__':
    if not __debug__:
        raise ValueError('enable assertions')
    run()
