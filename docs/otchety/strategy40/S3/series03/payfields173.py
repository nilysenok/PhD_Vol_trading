"""Reproduce the original service fields with confirmed amounts only, no scoring."""
import ast
import inspect
import importlib
import numpy as np
from flow3 import S3,S2,X,HERE,corr,r,s,log_entries,digest,demand
import extra,choice108,s3rating,s3pairs,live3
import author70,peer70
import json

KEYS = {76:'A B C A2 B2 C2',108:'A B C A0 B0 C0 A1 B1 C1 A2 B2 C2',116:'C F',
        134:'A B C G J F H',135:'A B G H',136:'A B C H G J',137:'A',
        1:'A H',138:'A B C H G J A2 B2 C2',139:'A B C H G J F E L A2 B2 C2',
        147:'C',171:'A B C D E F'}


def archive(n,key):
    root,where = (corr.BASE,X) if n==1 else (s.ROOT,S3 if n<110 else S2 if n<150 else HERE)
    path = where/f'log{n}.jsonl'
    events = list(map(json.loads,path.read_text().splitlines()))
    folder = root/str(n)/events[0]['attempt']
    demand(digest(folder/'journal.jsonl')==digest(path) and events[-1]['event']=='COMPLETE','log')
    demand(digest(folder/'result.json')==events[-1]['result']==digest(where/f'out{n}.json'),'result')
    source = folder/(key+'.npz')
    pins = [v['output'] for v in events if v['event']=='PAIR_AGREES' and v['name']==key]
    demand(pins==[digest(source)],'book')
    return np.load(source,allow_pickle=False)


def components(n):
    return [importlib.import_module(tag+str(n)) for tag in ('rules','peer')]


def truncated(fn):
    # The signed 135A function checks its final aggregate ledger after the last decision.
    tree = ast.parse(inspect.getsource(fn))
    code = tree.body[0]
    last = code.body[-2]
    demand(isinstance(last,ast.If) and ast.unparse(last.test)=="key == 'A'",'last guard')
    demand(isinstance(last.body[0],ast.Assign) and
           ast.unparse(last.body[0].value.func)=='money.ledger','only the final check')
    demand(len(last.body)==2 and isinstance(code.body[-1],ast.Return) and
           ast.unparse(code.body[-1].value)=='(x, w)','return')
    del code.body[-2]
    names = dict(fn.__globals__)
    exec(compile(tree,'<135 orders without final ledger>','exec'),names)
    return names[fn.__name__]


def fraction(n,key,g,lag):
    models = components(n)
    fields = ['held','fills','orders','weight']
    paths = []
    for m in models:
        inputs = dict(g)
        if hasattr(m,'features'):
            inputs.update(m.features(inputs))
        target = m.plan(inputs)[key]
        select = truncated(m.execute) if n==135 and key=='A' and m is models[0] else m.execute
        x,w = select(inputs,key,lag,target)
        paths.append(dict(x,weight=w))
    for k in fields:
        np.testing.assert_array_equal(paths[0][k],paths[1][k],err_msg=f'{n}{key} {lag} {k}')
    return {k:paths[0][k] for k in fields}


def replay(g,state,rights,lag):
    args = g['o'],state,rights,g['month'],*lag,False
    a,b = [mod.execute(*args) for mod in (author70,peer70)]
    for name in ('orders','fills','held'):
        np.testing.assert_array_equal(a[name],b[name])
    return a


def difference(left,right):
    assert left.shape==right.shape
    return int(np.count_nonzero(~((left==right)|(np.isnan(left)&np.isnan(right)))))


def check(n,k,book,static,live,log):
    support = {field:difference(value,book[field]) for field,value in static.items()}
    for label,lag in r.DELAYS.items():
        if label!='main' and k not in ('A','B','C'):
            continue
        observed = live(lag)
        changes = {field:difference(value,book[label+'_'+field]) for field,value in observed.items()}
        log('DELTA',rule=('X1' if n==1 else str(n))+k,scenario=label,
            indicators=support,changes=changes)


def fixed(n,f,g,log):
    if n==76:
        signals = extra.signals(g,n)
    elif n==108:
        rights,scores = choice108.ranks(n,f,g)
    else:
        rights,scores,starts = s3rating.rank(n,f,g)
    for k in KEYS[n].split():
        static = {}
        if n==76:
            signal,entitlement = signals[k],g['right']
            static['state'] = signal
        else:
            signal = g['k']
            static['rights'] = rights[k] if n==108 else rights[k].repeat(9,0)
            entitlement = rights[k].repeat(9,0)
            if n==108 and k in 'ABC':
                static['ranking'] = scores['ABC'.index(k)]
            elif n!=108:
                static['ranking'] = scores[k][starts]
        with archive(n,k) as book:
            def execute(lag):
                return replay(g,signal,entitlement,lag)
            check(n,k,book,static,execute,log)


def rotation(f,g,log):
    models = components(116)
    estimates = [m.measures(g,f) for m in models]
    for x,y in zip(*estimates):
        np.testing.assert_allclose(x,y,atol=1.1e-10,rtol=0)
    for k in ('C','F'):
        static = (dict(zip(('decisions','samples','barriers'),estimates[0])) if k=='F'
                  else dict(model=s3pairs.check(k,g,models,estimates,None)[2]))
        def execute(lag):
            st,rights,fills,*_ = s3pairs.check(k,g,models,estimates,lag)
            x = replay(g,st,rights,lag)
            np.testing.assert_array_equal(x['fills'],fills)
            return dict(x,signal=st,rights=rights)
        with archive(116,k) as book:
            check(116,k,book,static,execute,log)


def moving(f,g,log):
    d = dict(hh=f.hh,c=f.close,k=f.on.astype(bool),passed=f.passed,row=f.row,fresh=f.fresh,
             month=g['month'][::9],week=(f.ds.to_numpy(dtype='datetime64[D]').astype(int)+3)//7)
    for k in ('o','c','k','div'):
        d['hour_'+k] = g[k].reshape(-1,9,17)
    rights,events = live3.dated148.schedule(148,d)
    core = rights['C'],events['C']
    for k in KEYS[171].split():
        def execute(lag):
            x = live3.compare(171,d,g,core,k,lag)
            return dict(rights=x['team'].repeat(9,0),events=x['event'],
                        **{t:x[t] for t in ('reasons','orders','fills','held')})
        with archive(171,k) as book:
            check(171,k,book,{},execute,log)


def service(f,g,log):
    for n in KEYS:
        if n in (76,108,138,139):
            fixed(n,f,g,log)
        elif n==116:
            rotation(f,g,log)
        elif n==171:
            moving(f,g,log)
        else:
            for k in KEYS[n].split():
                with archive(n,k) as book:
                    check(n,k,book,{},lambda lag:fraction(n,k,g,lag),log)
