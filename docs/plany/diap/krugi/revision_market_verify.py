"""Only sealed, already calculated D-212 diagnostics. No source or strategy imports."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd

STATE = Path(__file__).resolve().parents[1]/'state'
IDS = ('C124:REF118-S5 C124:REF118-S6 C124:S5-3 C124:S6-3 '
       'C125:S5-2 C125:S6-3 C126:S5-3 C126:S6-2 C128:S5-1 '
       'C128:LOSS-S5 C128:S6-1 C128:ALL-S6').split()
KEYS = dict(D='i t d',H='i t d h',R='t d',J='i t',L='i j d',P='i j part field',
            T='i t entry',F='i t signal',U='i t entry',S='i p',C='i period',
            W='a b side state',V='a b p kind',O='i t entry')
VALUE = dict(D='present carry exp gn gi b dv u fee net rf xs buy sell',
             H='gn gi b dv u fee net',R='regime vol liq',
             T='exit net fee xs w5 bars nights width lo hi lc hc lo_at hi_at one three six evening first',
             F='route reason selected status entry exit wait fill opportunity',
             J='peak bottom recovery dd sync other',L='overlap',P='n cov corr loss',
             U='rank top1 top5 top10',S='n removed open open_removed top k positive share',
             W='n net k5',V='n net_a net_b k_a k_b out_a out_b both',
             C='net gross rf u fee xs limit',O='shift n at best last gain')
FLOAT = set(('exp gn gi b dv fee net rf xs lo hi lc hc one three six evening first wait fill '
             'dd sync other cov corr top k positive share net_a net_b k_a k_b k5 gross limit shift '
             'best last gain').split())
PAIRS = ['2/0','3/1','4/0','5/1','6/0','7/1','8/0','9/0','10/1','11/1','8/9','10/11']


def require(ok,*detail):
    if not ok:
        raise ValueError(detail)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(path,h=None):
    require(path.resolve()==path and path.is_file() and path.stat().st_nlink==1,'path',path.name)
    raw = path.read_bytes()
    require(h is None or h==sha(raw),'hash',path.name)
    return raw


def unique(pairs):
    require(len(pairs)==len(dict(pairs)),'duplicate')
    return dict(pairs)


def frame(raw,k):
    b = pd.read_parquet(io.BytesIO(raw))
    cols = KEYS[k].split()
    require(sorted(b)==sorted(cols+VALUE[k].split()),'schema',k)
    require(not b[cols].isna().any().any() and not b.duplicated(cols).any(),'key',k)
    require(pd.MultiIndex.from_frame(b[cols]).is_monotonic_increasing,'order',k)
    return b


def compare(k,a,b):
    require(len(a)==len(b) and set(a)==set(b),'shape',k)
    delta = 0.
    for field in sorted(a):
        l,r = a[field],b[field]
        na = l.isna().to_numpy()
        require(np.array_equal(na,r.isna().to_numpy()),'missing',k,field)
        x,y = l.to_numpy()[~na],r.to_numpy()[~na]
        if field in FLOAT and not (k=='V' and field=='b'):
            x,y = x.astype(float),y.astype(float)
            d = float(np.max(np.abs(x-y),initial=0.))
            require(np.isfinite(d) and d<=2e-12,'delta',k,field,d)
            require(np.array_equal(np.sign(x),np.sign(y)),'sign',k,field,int((np.sign(x)!=np.sign(y)).sum()))
            delta = max(delta,d)
        else:
            require(np.array_equal(x,y),'discrete',k,field)
    return delta


def publication(path,stage,role):
    text = read(path/'journal.jsonl')
    journal = [json.loads(row,object_pairs_hook=unique) for row in text.splitlines()]
    require(journal[0]['status']=='START' and journal[-1]['status']=='SUCCESS','run')
    units = {}
    for item in journal:
        units.setdefault(item['unit'],[]).append(item['status'])
    require(all(st==['START','SUCCESS'] for st in units.values()),'terminal')
    expected = {'run','meta124','meta125','meta126','meta128'}
    if stage=='A':
        expected.update(IDS)
    else:
        require(stage=='B','stage')
        expected.update(f'B{k}/{i}' for k in (1,2,3) for i in range(12))
        expected.update('pair/'+p for p in PAIRS)
    require(set(units)==expected and journal[0]['unit']==journal[-1]['unit']=='run','units')
    h = journal[-1]['manifest_sha256']
    m = json.loads(read(path/'manifest.json',h),object_pairs_hook=unique)
    require(m['role']==role and m['stage']==stage and m['ids']==IDS and m['inputs'],'identity')
    letters = 'DTFHJLPR' if stage=='A' else 'USVWCO'
    require(set(m['sha256'])=={k+'.parquet' for k in letters},'inventory')
    return m,h,sha(text)


def content(path,m,k):
    n = k+'.parquet'
    return frame(read(path/n,m['sha256'][n]),k)


def tie(a,b,label):
    require(math.isclose(float(a),float(b),rel_tol=0.,abs_tol=2e-12),'tie',label)


def reconcile(tables,stage):
    if stage=='A':
        d,t,f,h,j,p = [tables[k] for k in 'DTFHJP']
        require(len(j)==17*12 and len(p)==66*3*9,'panels')
        require(len(d)==12*len(tables['R']),'grid')
        require(len(t)==f.entry.notna().sum() and set(t.i)<=set(range(12)),'trades')
        require((np.abs(j.dd-j.sync-j.other)<=2e-12).all() and (j.dd<=0).all(),'drawdowns')
        require((np.abs(d.net-d.gn-d.gi-d.b-d.dv+d.fee)<=2e-12).all(),'daily')
        for i in range(12):
            day = d.loc[d.i==i]
            tr = t.loc[t.i==i]
            hh = h.loc[h.i==i]
            require(day.t.nunique()==17 and len(day)==17*day.d.nunique(),'grid')
            for field in ('net','gn','gi','b','dv','fee','u'):
                tie(math.fsum(day[field]),math.fsum(hh[field]),field)
            for field in ('net','fee','xs'):
                tie(math.fsum(day[field]),math.fsum(tr[field]),field)
    else:
        o,c,s,u = [tables[k] for k in 'OCSU']
        require(len(s)==36 and len(c)==96,'diagnostics')
        require(o[['n','at','best','last','gain']].isna().eq(o.gain.isna(),axis=0).all().all(),'open NA')
        o = o.loc[o.gain.notna()]
        require((o.gain>=0).all() and (np.abs(o.best-o['last']-o.gain)<=2e-12).all(),'exit')
        for row in s.itertuples():
            tie(row.top+row.k,c.loc[(c.i==row.i)&(c.period=='R'),'net'].item(),'top')
            require(row.n==int((u.i==row.i).sum()),'ranking')


def verify(stage,left,right):
    m,h,l = publication(left,stage,'author')
    n,g,r = publication(right,stage,'independent')
    key = 'ref' if stage=='A' else 'pairs'
    require(m[key]==n[key],'availability')
    results = dict(status='PASS',author_sha256=h,check_sha256=g,stage=stage,
                   journals=[l,r],availability=m[key],tables={})
    data = {}
    for name in sorted(m['sha256']):
        k = name[0]
        a,b = content(left,m,k),content(right,n,k)
        results['tables'][k] = dict(rows=len(a),columns=len(a.columns),max_delta=compare(k,a,b))
        data[k] = a
    reconcile(data,stage)
    return results


def write(target,stage,left,right):
    with target.open('x') as out:
        try:
            result = verify(stage,left,right)
        except BaseException as e:
            json.dump(dict(status='ERROR',stage=stage,error=str(e)[:180]),out)
            raise
        json.dump(result,out,sort_keys=True)
        out.flush()
        os.fsync(out.fileno())


def nested(x,y):
    if isinstance(x,dict):
        require(isinstance(y,dict) and x.keys()==y.keys(),'groups')
        return max((nested(x[k],y[k]) for k in x),default=0.)
    if isinstance(x,list):
        require(isinstance(y,list) and len(x)==len(y),'sequence')
        return max((nested(a,b) for a,b in zip(x,y)),default=0.)
    if isinstance(x,float):
        require(isinstance(y,float) and np.sign(x)==np.sign(y),'summary sign')
        tie(x,y,'summary')
        return abs(x-y)
    require(type(x)==type(y) and x==y,'literal')
    return 0.


def slices(target,agreement,pin,left,right):
    from revision_market_slices import reduce,save
    target.mkdir(exist_ok=False)
    def log(status,**kwargs):
        with (target/'journal.jsonl').open('a') as f:
            print(json.dumps(dict(status=status,comparison=pin,**kwargs)),file=f)
            f.flush()
            os.fsync(f.fileno())
    log('START')
    try:
        proof=json.loads(read(agreement,pin),object_pairs_hook=unique)
        require(proof['status']=='PASS' and proof['stage']=='A','agreement')
        outputs=[]
        for path,role,k in ((left,'author',0),(right,'independent',1)):
            m,h,j=publication(path,'A',role)
            require(h==proof[['author_sha256','check_sha256'][k]] and j==proof['journals'][k],'bindings')
            tables={name[0]:content(path,m,name[0]) for name in m['sha256']}
            z=reduce(tables)
            outputs.append(z)
            log('SAVED',role=role,**save(target/(role+'.json.gz'),z))
        delta=nested(*outputs)
    except BaseException as e:
        log('INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',error=str(e)[:160])
        raise
    log('SUCCESS',max_delta=delta)
