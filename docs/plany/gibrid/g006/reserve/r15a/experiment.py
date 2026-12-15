"""Build and freeze R15A codes/levels first. Join targets and score only afterwards."""
import csv
from collections import defaultdict
from datetime import date
from fractions import Fraction as Q
import hashlib
from pathlib import Path
import subprocess
import sys
import math
import pandas as pd

import gzip
import io
import platform
import metrics
from core import (DWEIGHT,NAMES,BASE,RULES,PAIRS,CONTRASTS,BRK,quarter,blocks,Fit,profiles,mature,sign,finite)
HERE=Path(__file__).resolve().parent
RES=HERE.parent
ROOT=RES.parents[4]
CARD=RES/'R15A.md'
OUT=HERE/'out'
SHA='64886e4d5817b0b572cb5b7979a713f67e9d44b957afed1e9e031c42e005d397'
SOURCE=ROOT.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
SPEC={2016:(10955,'2016-12-30','48325848f8399749a098964691f3421272fc8c29a538f0cc36ec734f0b33349b'),
      2018:(19557,'2018-12-29','71bbd0acf16fd2126d45a5dc49c3e55e82143ac5e2a34c8a935e045fbf8e1ebc')}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT)


def preflight():
    if not __debug__ or OUT.exists() or sys.argv[1:]!=['--approved-r15a']:
        raise ValueError('single authorised R15A only')
    if ROOT.name!='PhD_Vol_trading_gl3v_gibrid' or git('branch','--show-current').strip()!=b'gl3-v-gibrid':
        raise ValueError('workspace')
    assert sha(CARD.read_bytes())==SHA
    assert git('show','b9438b591:'+str(CARD.relative_to(ROOT)))==CARD.read_bytes()
    tests=subprocess.check_output([sys.executable,'-B','-W','error','-m','pytest','-q',
                                   '-p','no:cacheprovider','test_r15a.py'],cwd=HERE)
    OUT.mkdir(exist_ok=False)
    (OUT/'tests.txt').write_bytes(tests)


def read(end):
    n,last,expected=SPEC[end]
    day=pd.Timestamp(end,12,31)
    x=pd.read_parquet(SOURCE,columns=['ticker','date','rv'],filters=[
        ('date','>=',pd.Timestamp('2014-01-01')),('date','<=',day)])
    x=x.sort_values(['ticker','date']).reset_index(drop=True)
    digest=sha(pd.util.hash_pandas_object(x,index=False).to_numpy().tobytes())
    assert len(x)==n and digest==expected and set(x.ticker)==set(NAMES)
    assert x.date.min()==pd.Timestamp('2014-06-09') and x.date.max()==pd.Timestamp(last)
    assert x.date.dt.normalize().equals(x.date) and x.notna().all(axis=None)
    assert not x.duplicated(['ticker','date']).any() and x.rv.ge(0).all() and x.rv.map(math.isfinite).all()
    return x,dict(branch='E'+str(end),end=day.date(),rows=n,sha=digest)


def materialize(frame):
    data={}
    for name,q in frame.groupby('ticker',sort=False):
        data[name]=[(d,i,float(y)) for i,(d,y) in enumerate(zip(q.date.dt.date,q.rv))]
    return data



def dump(out,key,rows,fields=None):
    if fields is None:
        fields=list(dict.fromkeys(k for row in rows for k in row))
    with (out/(key+'.csv.gz')).open('xb') as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0,compresslevel=5) as z:
            with io.TextIOWrapper(z,encoding='utf-8',newline='') as fp:
                w=csv.DictWriter(fp,fieldnames=fields,lineterminator='\n')
                w.writeheader();w.writerows(rows)

def join(out,key,meta,rs):
    out[key].extend({**meta,**r} for r in rs)

def panel(name,h,rec,cut,stop):
    sm,log=mature(name,h,rec,cut)
    rows=defaultdict(list)
    rows['maturity']=log
    fit=Fit(sm)
    for rule in BASE:
        r=dict(rule=rule,n=fit.n,reason='short' if fit.n<22 else 'kappa_zero' if rule in fit.no else '')
        if fit.n>=22:
            model=fit.models[rule]
            ws=model.lo
            r.update(positive=sum(y>0 for y in model.hi),max_share=max(ws)/(fit.n*DWEIGHT),
                     ess=(fit.n*DWEIGHT)**2/sum(x*x for x in ws),
                     mass_neg=sum(z for z,(u,y) in zip(ws,sm) if u['g']<0)/DWEIGHT,
                     mass_pos=sum(z for z,(u,y) in zip(ws,sm) if u['g']>0)/DWEIGHT)
        rows['support'].append(r)
    train=[i for i in log if i['state']=='ok']
    assert len(train)==fit.n
    for j,(row,y) in enumerate(sm):
        r=dict(date=row['date'],tp=train[j]['tp'],g=row['g'])
        for rule in BASE:r[rule]=fit.models[rule].lo[j]/DWEIGHT if fit.n>=22 else None
        rows['weights'].append(r)
    for r in rec:
        if cut<=r['date']<stop:
            f,c,m,proof=fit.predict(r)
            for key,vals in zip(['forecasts','codes','mu','rounding'],[f,c,m,proof]):
                rows[key].append(dict(date=r['date'],**vals))
    for model in fit.models.values():
        r,c,m=model.export()
        rows['params'].append(r)
        rows['certificates'].append(c)
        rows['matrix'].extend(m)
    return rows

def compare_r14(saved):
    def records(key):
        with gzip.open(RES/'r14'/'out'/(key+'.csv.gz'),'rt') as fp:
            yield from csv.DictReader(fp)
    for key in ('forecasts','codes','mu'):
        cols=dict(forecasts={'W':'W','CW':'LW'},codes={'W':'W'},mu={'W':'W'})[key]
        n=0
        for r,t in zip(saved[key],records(key)):
            assert all(str(r[k])==t[k] for k in ('branch','block','h','ticker','date'))
            for k,old in cols.items():assert float(r[k])==float(t[old]),(r['date'],k)
            n+=1
        assert n==len(saved[key])==sum(1 for _ in records(key))
        print('R14 W exact',key,n)

def freeze(inputs,out):
    saved=defaultdict(list)
    queries=[]
    repeated={}
    frozen=[]
    for end,df in inputs.items():
        raw=materialize(df)
        prefix={}
        branch='E'+str(end)
        for i in NAMES:
            prefix[i]=profiles(i,raw[i])
            for r in prefix[i]:
                fields=dict(branch=branch,ticker=i,date=r['date'],u=r['u'],g=r['g'],ok=int(r['ok']),
                            logprec=' '.join(map(str,r.get('prec',[]))))
                for j,v,f in zip((5,22,63),r['E'],r['fb']):
                    fields['E'+str(j)]=v;fields['fb'+str(j)]=f
                for j,val in enumerate(r.get('W',[])):fields['W'+str(j)]=float(val)
                saved['features'].append(fields)
        for block,cut,stop in blocks(end):
            tags=dict(branch=branch,block=block,h=22)
            print('freeze',end,block,flush=True)
            data=[]
            checkpoint={k:len(saved[k]) for k in ('forecasts','codes','mu','rounding')}
            for name in NAMES:
                meta=dict(**tags,ticker=name)
                paths=panel(name,raw[name],prefix[name],cut,stop)
                if block.startswith('2015'):
                    if (block,name) in repeated:assert paths==repeated[block,name]
                    else:repeated[block,name]=paths
                for key,rs in paths.items():join(saved,key,meta,rs)
                for ff,cc,mm in zip(*[paths[k] for k in ('forecasts','codes','mu')]):
                    assert ff['date']==cc['date']==mm['date']
                    data.append((name,ff['date'],{**{r:ff[r] for r in RULES},'mu':mm,'codes':cc}))
            queries.append((tags,stop,data))
            for key,offset in checkpoint.items():
                table=saved[key][offset:]
                content=''.join(repr(row)+'\n' for row in table).encode()
                frozen.append(dict(**tags,file=key,rows=len(table),sha=sha(content)))
            print('locked',branch,block,sha(repr(frozen[-4:]).encode()),flush=True)
    saved['by_block']=frozen
    paths=[]
    for key,rs in saved.items():
        dump(out,key,rs)
        fname=key+'.csv.gz'
        paths.append(dict(file=fname,rows=len(rs),sha=sha((out/fname).read_bytes())))
    dump(out,'frozen',paths)
    print('FROZEN',sha((out/'frozen.csv.gz').read_bytes()),flush=True)
    compare_r14(saved)
    return queries

def labels(raw,tags,stop,queries):
    lookup={i:{t:j for t,j,y in h} for i,h in raw.items()}
    joined=[];scored=[]
    for i,t,f in queries:
        j=lookup[i][t]+22
        v,_,y=raw[i][j] if j<len(raw[i]) else (None,None,None)
        status='prefix' if not v else 'outside' if v>=stop else 'zero' if not y else 'ok'
        if status=='ok':
            assert v>t and quarter(t)==quarter(v) if 'Q' in tags['block'] else t.year==v.year
            scored.append((i,t,v,y,f))
        joined.append(dict(ticker=i,date=t,tp=v,y=y if status in ('ok','zero') else None,status=status))
    counts={i:sum(j==i for j,*_ in scored) for i in raw}
    for r in joined:
        r['num']=int(r['status']=='ok' and all(counts.values()))
        r['den']=len(raw)*counts[r['ticker']] if r['num'] else 1
    return joined,scored

def ledger(tags,scores):
    rows=[]
    def record(kind,rule,ticker,values):
        rows.append(dict(**tags,kind=kind,rule=rule,ticker=ticker,attempts=int(kind=='loss'),
                         full_openings=0,test2019_openings=0,**values))
    for rule in RULES:
        record('loss',rule,'ALL',scores[0][rule] if scores else dict(status='unavailable'))
    for pair in CONTRASTS:
        record('contrast',pair,'ALL',scores[0][pair] if scores else dict(status='unavailable'))
        if 'Q' not in tags['block']:
            for i in NAMES:
                rec=dict(status='unavailable')
                if scores:
                    entry=scores[1][pair,i]
                    rec=dict(**entry,status='eligible' if entry['eligible_rows'] else 'unavailable')
                record('name',pair,i,rec)
    return rows

def assess(queries,inputs,out):
    raw={int(k):materialize(v) for k,v in inputs.items()}
    saved=defaultdict(list);all_rows=[];seen={}
    for tags,stop,query in queries:
        print('score',tags,flush=True)
        end=int(tags['branch'][1:])
        facts,rr=labels(raw[end],tags,stop,query)
        proofs=[]
        scores=metrics.audit(rr,NAMES,proofs)
        decision=metrics.decide(tags,scores,rr)
        rows=ledger(tags,scores)
        join(saved,'labels',tags,facts)
        join(saved,'proofs',tags,proofs)
        if scores:
            join(saved,'dates',tags,scores[2])
        saved['decision'].extend(decision)
        if tags['block'].startswith('2015'):
            current=[{k:v for k,v in row.items() if k!='branch'} for row in rows+decision]
            if tags['block'] in seen:assert current==seen[tags['block']]
            else:seen[tags['block']]=current
        all_rows.extend(rows)
    saved['verdict']=metrics.conclude(saved['decision'])
    assert len(all_rows)==858 and sum(r['attempts'] for r in all_rows)==234
    assert len({tuple(r[k] for k in ('branch','block','h','kind','rule','ticker')) for r in all_rows})==858
    for key,rows in saved.items():dump(out,key,rows)
    dump(out,'R15A_EARLY_LEDGER',all_rows)
    for r in saved['verdict']:print(r,flush=True)

def run():
    preflight()
    inputs={};refs=[]
    print(platform.python_version(),pd.__version__,flush=True)
    for end in SPEC:
        inputs[end],meta=read(end)
        refs.append(meta)
    df=inputs[2018]
    pd.testing.assert_frame_equal(inputs[2016],df[df.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
    dump(OUT,'inputs',refs)
    q=freeze(inputs,OUT)
    assess(q,inputs,OUT)
    paths=[CARD,*sorted(HERE.glob('*.py')),*sorted(OUT.glob('*.csv.gz')),*sorted(OUT.glob('*.txt'))]
    dump(OUT,'manifest',[dict(path=str(p.relative_to(ROOT)),sha=sha(p.read_bytes())) for p in paths])
    print('PASS R15A internal checks, pending independent verification.',flush=True)

if __name__=='__main__':run()
