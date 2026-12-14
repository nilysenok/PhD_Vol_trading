"""One fixed R publication digest, no signals or market-data imports."""
import csv
import hashlib
import io
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
D = Path('docs/plany/diap')
INDEX = '72b5d8004e459c1d4070ae3f70cfb7eeafd3ef99618010ec68b6e792c40e8661'
REG = '855b464be0a7b043ef1cf9acc30aee61c16602b681806c2769d8a510fbf26dea'
PAIRS = {117:'aa454a161b5ee2343ea972e57d031144c424e88ed65130bb8a2887a780583cd6',
         118:'23d3722e7e91c78a8100ffab0f0b8fcdf4571e4363854d5f647fc26f9a65fd9f'}
GOAL = {'S5':[1.28,1.8,-1.9,57.8],'S6':[2.06,3.7,-4.7,61.4]}
Y = 'sharpe_ew dohodnost_pct prosadka_pct dolya_pribylnyh_dnej_pct'.split()
HEADER = 'n opisanie_ili_pravilo R_sharpe_ew R1_sharpe_ew R2_sharpe_ew R_dohodnost_pct R_prosadka_pct R_dolya_pribylnyh_dnej_pct'.split()
EXTRA = 'krug strategiya nomer hash povtor_stroki sha_koda klyuch_vhodov R_n_dnej pustoj dopushchen'.split()
PATTERN = r'prosmotry_c([0-9]+)([a-z][a-z0-9_]*|_[a-z0-9_]+)?_S([56])\.csv'
EARLY = sorted(set(range(100,122))-{108,111})
LATE = [124,125,126,128]


class ContractError(ValueError):
    pass


def guard(ok,reason):
    if not ok:
        raise ContractError(reason)


def one(pairs):
    obj = dict(pairs)
    guard(len(obj)==len(pairs),'duplicate JSON key')
    return obj


def sha(b):
    return hashlib.sha256(b).hexdigest()


def decode(b):
    return json.loads(b.decode(),object_pairs_hook=one)


def exact(x):
    guard(type(x) in (float,int) and math.isfinite(x),'invalid number')
    return float(x)


def decimal(s):
    try:
        x = float(s)
        return x if math.isfinite(x) else None
    except ValueError:
        return None


def row(y,s,extra):
    if None in y:
        return [y,None,None,extra]
    gap = [v-g for v,g in zip(y,GOAL[s])]
    return [y,gap,''.join('1' if v>=0 else '0' for v in gap),extra]


def geometry(rows,ids):
    vectors = {}
    for key in ids:
        vectors.setdefault(tuple(rows[key][0]),[]).append(key)
    points = list(vectors)
    n = len(points)
    x = np.asarray(points,dtype=float).reshape(n,4)
    masks = np.array([int(rows[vectors[y][0]][2],2) for y in points],dtype=int)
    hist = np.bincount(masks,minlength=16).tolist()
    maxima = []
    for i in range(4):
        ok = (masks | (8>>i))==15
        if not ok.any():
            maxima.append(None)
            continue
        top = float(x[ok,i].max())
        tied = np.flatnonzero(ok & (x[:,i]==top))
        maxima.append([top,sorted(k for j in tied for k in vectors[points[j]])])
    counts = np.zeros((6,5),dtype=np.int64)
    boundary = []
    for base in range(0,n,128):
        stop = min(n,base+128)
        left = x[base:stop,None,:]
        gt,lt = left>x,left<x
        dominated = (lt.any(axis=2)&~gt.any(axis=2)).any(axis=1)
        boundary.extend(k for j in np.flatnonzero(~dominated) for k in vectors[points[base+j]])
        where = np.arange(base,stop)[:,None]<np.arange(n)
        cmp = gt.astype(np.int8)-lt
        for h,(i,j) in enumerate(combinations(range(4),2)):
            a,b = cmp[:,:,i],cmp[:,:,j]
            prod = a*b
            for z,c in enumerate((prod>0,prod<0,(a==0)&(b!=0),(a!=0)&(b==0),(a==0)&(b==0))):
                counts[h,z] += np.count_nonzero(c & where)
    guard(np.all(counts.sum(axis=1)==n*(n-1)//2),'conflict accounting')
    return [len(ids),n,sorted(boundary),hist,maxima,counts.tolist()]


def publication(z,s,gate,entries):
    m,c,f,p = (z[k] for k in ('metrics','control','margin','passed'))
    y = [exact(m[k]) for k in Y]
    years = m['years']
    guard(set(years)==set(map(str,range(2015,2022))),'years')
    margins = dict(sharpe=y[0]-1.5,drawdown=y[2]-exact(c['prosadka_pct']),
                   measure=exact(c['mera'])-exact(m['mera']),years=min(map(exact,years.values())),
                   without_best5=exact(m['without_best5'])-(.7 if s=='S5' else 1.))
    guard(set(f)==set(p)==set(margins),'margin keys')
    for k,v in margins.items():
        guard(abs(v-exact(f[k]))<=2e-12,'margin '+k)
        guard(p[k] is (v>0 if k=='years' else v>=0),'gate '+k)
    if gate is not None:
        guard(set(gate['primary'])==set(p) and all(gate['primary'][k] is v for k,v in p.items()),'primary')
    present = exact(m['ekspoziciya_pct'])>0
    if entries is not None:
        guard(type(entries) is int and entries>=0 and present==(entries>0),'entries')
    return row(y,s,[m,c,f,p,gate,entries]),present,all(p.values())


def names(n):
    if n==128:
        return {'S5-1','S5-2','S6-1'}
    return {f'{s}-{j}' for s in GOAL for j in (1,2,3)}


class Review:
    def __init__(self,root):
        self.root = root
        self.rows,self.groups,self.inputs = {},{},{}
        self.centres = {}

    def read(self,rel,digest):
        path = self.root/rel
        guard(path.resolve()==path and path.is_relative_to(self.root) and path.is_file(),'unsafe file')
        key = rel.as_posix()
        guard(key not in self.inputs,'repeated input')
        b = path.read_bytes()
        guard(sha(b)==digest,'wrong SHA '+key)
        self.inputs[key] = digest
        return b

    def centres_read(self,index):
        def read(rel):
            return decode(self.read(D/rel,index['json'][rel][0]))
        early = read('state/retro_detail.json')
        guard(set(early)=={f'C{n}:{k}' for n in EARLY for k in names(n)},'early inventory')
        for n in EARLY+LATE:
            if n in LATE:
                obj = read(f'state/analiz{n}_author_01/analysis.json')
                guard(set(obj['gate'])==names(n),'late inventory')
            for k in sorted(names(n)):
                key,s = f'C{n}:{k}',k[:2]
                if n in EARLY:
                    z = early[key]
                    gate,entries = None,z['daily']['entries']
                    guard(entries is not None,'missing entries')
                else:
                    z = obj['details'][k]['gate']
                    gate,entries = obj['gate'][k],None
                    guard(isinstance(gate,dict),'missing late gate')
                self.rows[key],live,passed = publication(z,s,gate,entries)
                self.centres[key] = n,s,live,passed,False

    def neighbors(self,n,digest):
        rel = Path(f'data/run/diap_c{n}_pair_author_01')
        lines = self.read(rel/'lifecycle.jsonl',digest).splitlines()
        expected = {f'C117:S5-3:q{j}/10' if n==117 else f'C118:S5-1:offset{j}' for j in (-1,1)}
        pending,seen = {},set()
        for line in lines:
            e = decode(line)
            status = e['status']
            guard(status not in ('ERROR','INTERRUPTED'),'failed pair')
            if 'attempt_id' not in e:
                guard(status not in ('START','SUCCESS'),'missing attempt')
                continue
            uid,key = e['attempt_id'],e['name']
            fields = ('attempt_id','name','strategy','run_id','provenance_sha256')
            guard(re.fullmatch('[a-zA-Z0-9_-]+',uid) and key in expected and e['strategy']=='S5','pair metadata')
            if status=='START':
                guard(uid not in seen,'duplicate start')
                pending[uid] = e
                seen.add(uid)
                continue
            guard(status=='SUCCESS' and uid in pending,'pair terminal')
            start = pending.pop(uid)
            guard(all(e[k]==start[k] for k in fields),'pair crossbinding')
            path = f'id_{key.encode().hex()}_{uid}/manifest.json'
            guard(e['manifest']==path,'manifest location')
            m = decode(self.read(rel/path,e['manifest_sha256']))
            guard(all(e[k]==m[k] for k in fields) and set(m['views'])=={'primary'},'pair manifest')
            metrics = m['views']['primary']['metrics']
            self.rows[key] = row([exact(metrics[k]) for k in Y],'S5',[exact(metrics[k]) for k in ('R1','R2')])
            self.centres[key] = n,'S5',exact(metrics['ekspoziciya_pct'])>0,False,True
            expected.remove(key)
        guard(not expected and not pending and len(seen)==2,'pair inventory')

    def modern(self):
        for frame,nums in [('unit',EARLY[:3]),('c103',[103]),('full',EARLY[4:]+LATE)]:
            for n in nums:
                for s in GOAL:
                    slices = ['all','primary']+(['diagnostic','neighbors'] if frame=='full' else [])
                    for kind in slices:
                        self.groups[f'{frame}/{s}/{kind}/{n}'] = [
                            key for key,(j,strat,live,passed,neighbor) in self.centres.items()
                            if j in nums and j<=n and s==strat and live
                            and (j!=109 or kind=='diagnostic') and (passed or kind!='primary')
                            and (not neighbor or kind=='neighbors')]

    def registry(self,index):
        counts = {}
        stream = csv.reader(io.StringIO(self.read(D/'cel/reestr.csv',REG).decode(),newline=''),strict=True)
        head = next(stream)
        guard(len(head)==len(set(head)),'registry header')
        ix = [head.index(k) for k in EXTRA]
        iy = [head.index('R_'+k) for k in Y]
        for j,r in enumerate(stream,2):
            if not r:
                continue
            guard(len(r)==len(head),'registry width')
            s = r[ix[1]]
            if s not in GOAL:
                continue
            k = r[ix[0]]
            guard(k.isdigit(),'registry round')
            if int(k)>=100:
                continue
            extra = [r[i] for i in ix]
            guard(all(re.fullmatch('[a-zA-Z0-9._-]*',v) for v in extra),'registry metadata')
            guard(all(not extra[i] or extra[i].isdigit() for i in (2,4,7,8,9)),'registry digits')
            y = [decimal(r[i]) for i in iy]
            key = f'r/{j}'
            self.rows[key] = row(y,s,extra)
            count = counts.setdefault(k+'/'+s,[0,0])
            count[0] += 1
            count[1] += int(None not in y)
            code,inputs,days,empty = extra[5:9]
            if None not in y and empty=='0' and code and inputs and days and int(days)>0:
                self.groups.setdefault(f'r/{s}/{code}/{inputs}/{int(days)}',[]).append(key)
        guard(counts=={k:v for k,v in index['registry'].items() if int(k.split('/')[0])<100},'registry counts')

    def attempts(self,index):
        for name,rec in index['csv'].items():
            m = re.fullmatch(PATTERN,name)
            if not m or rec is None or not 1<=int(m[1])<=99:
                continue
            s = 'S'+m[3]
            group = self.groups.setdefault(f'p/{s}/{int(m[1])}',[])
            b = self.read(D/'cel'/name,rec[0])
            stream = csv.reader(io.StringIO(b.decode(),newline=''),strict=True)
            guard(next(stream)==HEADER,'attempt header')
            bad,total,complete = [],0,0
            for j,r in enumerate(stream,2):
                if not r:
                    continue
                total += 1
                if len(r)!=len(HEADER):
                    bad.append([j,len(r)])
                    continue
                key = f'p/{name}/{j}'
                y = [decimal(r[i]) for i in (2,5,6,7)]
                self.rows[key] = row(y,s,[decimal(r[i]) for i in (3,4)])
                if None not in y:
                    group.append(key)
                    complete += 1
            guard([total,complete]==rec[1:] and bad==index['malformed'].get(name,[]),'attempt counts')

    def result(self):
        index = decode(self.read(D/'state/revision_index_author_02/index.json',INDEX))
        self.centres_read(index)
        for n,h in PAIRS.items():
            self.neighbors(n,h)
        self.modern()
        self.registry(index)
        self.attempts(index)
        return dict(inputs=self.inputs,rows=self.rows,sets={k:geometry(self.rows,v) for k,v in self.groups.items()})


def run():
    out = ROOT/D/'state/revision_pareto_author_01'
    guard(out.parent.resolve()==out.parent,'output parent')
    out.mkdir(exist_ok=False)
    with (out/'journal.jsonl').open('x') as f:
        def log(status,**kw):
            print(json.dumps(dict(status=status,**kw)),file=f,flush=True)
            os.fsync(f.fileno())
        log('START',code=sha(Path(__file__).read_bytes()),card=sha((ROOT/D/'kartochki/REVISION_PARETO.md').read_bytes()),
            git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
        try:
            result = Review(ROOT).result()
            b = json.dumps(result,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
            with (out/'pareto.json').open('xb') as handle:
                handle.write(b)
                handle.flush()
                os.fsync(handle.fileno())
            log('SUCCESS',sha256=sha(b))
        except BaseException as e:
            log('ERROR',reason=str(e) if type(e) is ContractError else type(e).__name__)
            raise


if __name__=='__main__':
    run()
