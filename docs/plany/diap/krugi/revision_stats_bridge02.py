"""Only sealed market A daily net and published statistical margins, no backtest."""
from collections import defaultdict
from datetime import date
import json
import math
import os
from pathlib import Path
import numpy as np
from revision_market_verify import STATE, IDS, compare, frame, publication, read, require, sha, unique
from revision_stats_verify import walk

YEARS = tuple(str(i) for i in range(2015,2022))
QUARTERS = tuple(y+'-Q'+str(q) for y in YEARS for q in range(1,5))
PAPERS = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
CENTRES = (2,3,4,5,6,7,8,10)
TOL = 2e-12
OUT = 'revision_stats_bridge_01'
COMPARE = 'revision_market_compare_01.json'


def load_json(payload):
    return json.loads(payload.decode('utf-8'),object_pairs_hook=unique)


def stats(base, hashes):
    panels = []
    for side in ('author','check'):
        folder = base/f'revision_stats_{side}_01'
        data = read(folder/'journal.jsonl')
        log = [load_json(line) for line in data.splitlines()]
        require(log[0]['status']=='START' and log[-1]['status']=='SUCCESS','stats seals')
        require(all(r['status'] in ('KEY','EVALUATED') for r in log[1:-1]),'stats ledger')
        raw = read(folder/'result.json',log[-1]['sha256'])
        hashes[folder.name] = dict(journal=sha(data),result=sha(raw))
        panels.append(load_json(raw))
    delta = max(walk(*panels))
    data = panels[0]
    require(data['m']==156 and data['N']==20534,'scope')
    for s in 'AB':
        rows = data[s]['rows']
        require(len(rows)==156 and set(IDS)&set(rows)=={IDS[i] for i in CENTRES},'intersection')
    return data,delta


def market(base, hashes):
    raw = read(base/COMPARE)
    hashes[COMPARE] = sha(raw)
    result = load_json(raw)
    require(result['status']=='PASS' and result['stage']=='A','market A gate')
    require(set(result['tables'])==set('DTFHJLPR'),'A tables')
    require(all(0<=v['max_delta']<=TOL for v in result['tables'].values()),'A differences')
    daily = []
    for i,(tag,role) in enumerate([('author','author'),('check','independent')]):
        path = base/('revision_market_author_01' if tag=='author' else 'revision_market_check_02')
        meta,manifest,journal = publication(path,'A',role)
        require(manifest==result[tag+'_sha256'] and journal==result['journals'][i],'A binding')
        require(meta['ref']==result['availability'],'A reference')
        payload = read(path/'D.parquet',meta['sha256']['D.parquet'])
        require(len(payload)==(path/'D.parquet').stat().st_size,'D size')
        hashes[path.name] = dict(manifest=manifest,journal=journal,D=sha(payload),size=len(payload))
        d = frame(payload,'D')
        require(d.shape==(result['tables']['D']['rows'],result['tables']['D']['columns']),'D shape')
        daily.append(d)
    require(compare('D',*daily)==result['tables']['D']['max_delta'],'D comparator')
    return daily


def associate(dates):
    calendar = {}
    for d in dates:
        when = date.fromisoformat(d)
        require(when.isoformat()==d and '2015-01-01'<=d<='2021-12-30','date')
        calendar[d] = d[:4]+'-Q'+str(1+(when.month-1)//3)
    require(set(calendar.values())==set(QUARTERS),'coverage')
    return calendar


def close(x,y):
    require(type(x) in (float,int) and type(y) in (float,int) and abs(x-y)<=TOL,'money')
    return abs(x-y)


def summarize(d):
    require(set(d.i)==set(range(12)) and set(d.t)==set(PAPERS),'universe')
    require(d.i.dtype.kind in 'iu' and d.net.dtype.kind=='f' and d.net.dtype.itemsize==8,'units')
    require(np.isfinite(d.net).all() and not d.duplicated(['i','t','d']).any(),'D integrity')
    cal = associate(d.d.unique())
    require(len(d)==12*len(PAPERS)*len(cal),'complete panel')
    rows = {}
    for i,g in d.groupby('i'):
        z = defaultdict(list)
        for t,dt,v in g.sort_values(['d','t'])[['t','d','net']].itertuples(index=False,name=None):
            for label in (t,dt[:4],cal[dt],t+'/'+dt[:4],t+'/'+cal[dt]):
                z[label].append(v)
        r = rows[IDS[i]] = {k:math.fsum(vec) for k,vec in z.items()}
        for p in PAPERS:
            close(r[p],math.fsum(r[p+'/'+y] for y in YEARS))
        for y in YEARS:
            slices = [q for q in QUARTERS if q.startswith(y)]
            for prefix in ['']+[p+'/' for p in PAPERS]:
                close(r[prefix+y],math.fsum(r[prefix+q] for q in slices))
        for period in YEARS+QUARTERS:
            close(r[period],math.fsum(r[t+'/'+period] for t in PAPERS))
    return rows


def reconcile(left,right,panel):
    maximum = max(close(v,right[k][col]) for k,row in left.items() for col,v in row.items())
    def sign(v):
        return (v>0)-(v<0)
    require(all(sign(v)==sign(right[k][col]) for k,row in left.items() for col,v in row.items()),'sign')
    mismatches = []
    deltas = {}
    for name,rows in [('author',left),('independent',right)]:
        for branch in 'AB':
            errors = []
            for i in CENTRES:
                key = IDS[i]
                for axis,cols in [('Y',YEARS),('P',PAPERS)]:
                    saved = panel[branch]['rows'][key][axis]['values']
                    require(len(saved)==len(cols),'axis')
                    for col,value in zip(cols,saved):
                        actual = rows[key][col]/17
                        errors.append(close(actual,value))
                        if sign(actual)!=sign(value):
                            mismatches.append([name,branch,key,col,actual,value])
            deltas[name+'/'+branch] = dict(n=len(errors),max_delta=max(errors))
    return dict(rows=left,market_max_delta=maximum,comparisons=deltas,sign_differences=mismatches,
                excluded={k:'outside F' for i,k in enumerate(IDS) if i not in CENTRES},
                quarters_in_F=False,units='unweighted D.net, comparison to F divided by 17')


def write(stream, item):
    print(json.dumps(item,sort_keys=True,allow_nan=False,separators=(',',':')),file=stream,flush=True)
    os.fsync(stream.fileno())


def run(base):
    require(base.resolve()==base,'state path')
    output = base/OUT
    output.mkdir(exist_ok=False)
    hashes = {}
    with (output/'journal.jsonl').open('x') as f:
        write(f,dict(status='START',code=sha(read(Path(__file__).resolve()))))
        phase = 'market A'
        try:
            a,b = market(base,hashes)
            phase = 'statistics'
            panel,delta = stats(base,hashes)
            phase = 'daily aggregation'
            obj = reconcile(summarize(a),summarize(b),panel)
            phase = 'publication'
            target = output/'result.json'
            with target.open('x') as stream:
                write(stream,dict(obj,inputs=hashes,stats_max_delta=delta))
            write(f,dict(status='SUCCESS',sha256=sha(read(target))))
        except BaseException as e:
            write(f,dict(status='INTERRUPTED' if isinstance(e,(KeyboardInterrupt,SystemExit))
                         else 'ERROR',phase=phase,kind=type(e).__name__,inputs=hashes))
            raise


if __name__=='__main__':
    run(STATE)
