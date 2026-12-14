"""Second implementation. Pair signs on unique coordinates, not rounded scores."""
import csv
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import re
from collections import defaultdict
import numpy as np

D = Path(__file__).resolve().parents[1]
ROOT = D.parents[2]
GOAL = {'S5':[1.28,1.8,-1.9,57.8],'S6':[2.06,3.7,-4.7,61.4]}
Y = ['sharpe_ew','dohodnost_pct','prosadka_pct','dolya_pribylnyh_dnej_pct']
REG = '855b464be0a7b043ef1cf9acc30aee61c16602b681806c2769d8a510fbf26dea'
LOCK = '72b5d8004e459c1d4070ae3f70cfb7eeafd3ef99618010ec68b6e792c40e8661'
LIFE = {117:'aa454a161b5ee2343ea972e57d031144c424e88ed65130bb8a2887a780583cd6',
        118:'23d3722e7e91c78a8100ffab0f0b8fcdf4571e4363854d5f647fc26f9a65fd9f'}
HEAD = 'n opisanie_ili_pravilo R_sharpe_ew R1_sharpe_ew R2_sharpe_ew R_dohodnost_pct R_prosadka_pct R_dolya_pribylnyh_dnej_pct'.split()


def need(cond,msg):
    if not cond:
        raise ValueError(msg)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def unique(pairs):
    result = dict(pairs)
    need(len(pairs)==len(result),'duplicate key')
    return result


def numeric(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except ValueError:
        return None


def vector(y,strategy,extra):
    if None in y:
        return [y,None,None,extra]
    gap = [a-b for a,b in zip(y,GOAL[strategy])]
    return [y,gap,''.join(str(int(v>=0)) for v in gap),extra]


def criteria(g,s):
    m,c = g['metrics'],g['control']
    need(set(m['years'])==set(map(str,range(2015,2022))),'years')
    parts = dict(sharpe=m['sharpe_ew']-1.5,measure=c['mera']-m['mera'],
                 drawdown=m['prosadka_pct']-c['prosadka_pct'],years=min(m['years'].values()),
                 without_best5=m['without_best5']-(.7 if s=='S5' else 1.))
    flags = {k:v>0 if k=='years' else v>=0 for k,v in parts.items()}
    need(all(abs(v-g['margin'][k])<=2e-12 for k,v in parts.items()) and flags==g['passed'],'margin')
    return all(flags.values())


def reduce_set(rows,keys):
    per = defaultdict(list)
    for k in sorted(keys):
        per[tuple(rows[k][0])].append(k)
    n = len(per)
    masks = [0]*16
    x = np.asarray(list(per)).reshape(n,4)
    for ids in per.values():
        masks[int(rows[ids[0]][2],2)] += 1
    front = []
    signs = np.zeros((6,5),dtype=np.int64)
    for i,point in enumerate(per):
        higher,lower = x>point,x<point
        if not (higher.any(1)&~lower.any(1)).any():
            front.extend(per[point])
        dif = higher[:i].astype(np.int8)-lower[:i].astype(np.int8)
        for jj,(a,b) in enumerate(itertools.combinations(range(4),2)):
            u,v = dif[:,a],dif[:,b]
            prod = u*v
            signs[jj] += [np.count_nonzero(prod>0),np.count_nonzero(prod<0),
                          np.count_nonzero((u==0)&(v!=0)),np.count_nonzero((v==0)&(u!=0)),
                          np.count_nonzero((u==0)&(v==0))]
    need((signs.sum(1)==n*(n-1)//2).all(),'pair count')
    cond = []
    for i in range(4):
        subset = [k for k in keys if rows[k][2] in ('1111','1'*i+'0'+'1'*(3-i))]
        if not subset:
            cond.append(None)
        else:
            top = max(rows[k][0][i] for k in subset)
            cond.append([top,sorted(k for k in subset if rows[k][0][i]==top)])
    return [len(keys),n,sorted(front),masks,cond,signs.tolist()]


class Study:
    def __init__(self,log):
        self.log = log
        self.files,self.rows,self.groups = {},{},defaultdict(list)

    def raw(self,p,h):
        need(p.is_relative_to(ROOT) and p.resolve()==p and p.is_file(),'path')
        rel = p.relative_to(ROOT).as_posix()
        self.log('READ',name=rel)
        b = p.read_bytes()
        need(sha(b)==h,'SHA')
        self.files[rel] = h
        return b

    def legacy(self,idx):
        raw = self.raw(D/'cel/reestr.csv',REG)
        r = csv.reader(io.StringIO(raw.decode(),newline=''),strict=True)
        head = next(r)
        cols = 'krug strategiya nomer hash povtor_stroki sha_koda klyuch_vhodov R_n_dnej pustoj dopushchen'.split()
        counts = defaultdict(lambda:[0,0])
        for i,row in enumerate(r,2):
            if not row:
                continue
            need(len(row)==len(head),'registry shape')
            if row[head.index('strategiya')] not in GOAL:
                continue
            meta = [row[head.index(c)] for c in cols]
            need(all(re.fullmatch(r'[\w.\-]*',v) for v in meta),'metadata')
            k,s,_,_,_,code,inp,nd,empty,_ = meta
            y = [numeric(row[head.index('R_'+v)]) for v in Y]
            a = counts[k+'/'+s]
            a[0] += 1
            a[1] += int(None not in y)
            if int(k)>=100:
                continue
            key = 'r/'+str(i)
            self.rows[key] = vector(y,s,meta)
            if empty=='0' and code and inp and nd.isdigit() and int(nd)>0 and None not in y:
                self.groups[f'r/{s}/{code}/{inp}/{int(nd)}'].append(key)
        need(counts==idx['registry'],'registry index')
        for basename,stats in idx['csv'].items():
            m = re.fullmatch(r'prosmotry_c([0-9]+)([a-z][a-z0-9_]*|_[a-z0-9_]+)?_S([56])\.csv',basename)
            if not stats or not m or not 1<=int(m[1])<=99:
                continue
            s = 'S'+m[3]
            bag = self.groups[f'p/{s}/{int(m[1])}']
            raw = self.raw(D/'cel'/basename,stats[0])
            r = csv.reader(io.StringIO(raw.decode(),newline=''),strict=True)
            need(next(r)==HEAD,'csv header')
            total,complete,bad = 0,0,[]
            for i,row in enumerate(r,2):
                if not row:
                    continue
                total += 1
                if len(row)!=8:
                    bad.append([i,len(row)])
                    continue
                y = [numeric(row[j]) for j in (2,5,6,7)]
                key = f'p/{basename}/{i}'
                self.rows[key] = vector(y,s,[numeric(row[3]),numeric(row[4])])
                if None not in y:
                    bag.append(key)
                    complete += 1
            need(stats[1:]==[total,complete] and bad==idx['malformed'].get(basename,[]),'coverage')

    def pair(self,n):
        root = ROOT/f'data/run/diap_c{n}_pair_author_01'
        data = self.raw(root/'lifecycle.jsonl',LIFE[n])
        starts,done = {},set()
        for line in data.splitlines():
            item = json.loads(line,object_pairs_hook=unique)
            need(item['status'] not in ['ERROR','INTERRUPTED'],'error')
            if 'attempt_id' not in item:
                continue
            a = item['attempt_id']
            if item['status']=='START':
                need(a not in starts,'dup attempt')
                starts[a] = item
                continue
            need(item['status']=='SUCCESS' and a in starts and a not in done,'terminal')
            done.add(a)
            key = item['name']
            need(item['manifest']==f'id_{key.encode().hex()}_{a}/manifest.json','manifest')
            rec = json.loads(self.raw(root/item['manifest'],item['manifest_sha256']),object_pairs_hook=unique)
            for k in 'attempt_id name strategy run_id provenance_sha256'.split():
                need(starts[a][k]==item[k]==rec[k],'bindings')
            need(set(rec['views'])=={'primary'},'view')
            yield key,rec['views']['primary']['metrics']
        need(len(starts)==len(done)==2,'pair set')

    def modern(self,idx):
        by = {}
        def source(p):
            return json.loads(self.raw(D/p,idx['json'][p][0]),object_pairs_hook=unique)
        old = source('state/retro_detail.json')
        rounds = [*range(100,108),109,110,*range(112,122),124,125,126,128]
        for n in rounds:
            if n>121:
                new = source(f'state/analiz{n}_author_01/analysis.json')
            for s in GOAL:
                for j in range(1,4):
                    label = f'{s}-{j}'
                    if n==128 and label not in ('S5-1','S5-2','S6-1'):
                        continue
                    key = f'C{n}:'+label
                    g = old[key] if n<=121 else new['details'][label]['gate']
                    metrics = g['metrics']
                    gate = new['gate'][label] if n>121 else None
                    entries = old[key]['daily']['entries'] if n<=121 else None
                    ok = criteria(g,s)
                    need(not gate or gate['primary']==g['passed'],'primary')
                    need(entries is None or (entries>0)==(metrics['ekspoziciya_pct']>0),'entries')
                    extra = [metrics,g['control'],g['margin'],g['passed'],gate,entries]
                    by[key] = (n,s,metrics,ok,extra,False)
        need(len(by)==141 and len(old)==120,'all centres')
        for n in LIFE:
            pairs = dict(self.pair(n))
            wanted = ['C117:S5-3:q-1/10','C117:S5-3:q1/10'] if n==117 else ['C118:S5-1:offset-1','C118:S5-1:offset1']
            need(set(pairs)==set(wanted),'neighbors')
            for key,m in pairs.items():
                by[key] = (n,'S5',m,False,[m['R1'],m['R2']],True)
        for key,(n,s,m,ok,extra,neighbor) in by.items():
            y = [m[k] for k in Y]
            need(all(type(v) in (float,int) and math.isfinite(v) for v in y+[m['ekspoziciya_pct']]),'finite')
            self.rows[key] = vector(y,s,extra)
            if m['ekspoziciya_pct']<=0:
                continue
            phase = 'unit' if n<103 else 'c103' if n==103 else 'full'
            for r in rounds:
                if r<n or (phase=='unit' and r>102) or (phase=='c103' and r!=103):
                    continue
                kinds = {'all':n!=109 and not neighbor,'primary':n!=109 and ok}
                if phase=='full':
                    kinds.update(diagnostic=not neighbor,neighbors=n!=109)
                for tag,keep in kinds.items():
                    ids = self.groups[f'{phase}/{s}/{tag}/{r}']
                    if keep:
                        ids.append(key)

    def execute(self):
        idx = json.loads(self.raw(D/'state/revision_index_author_02/index.json',LOCK),object_pairs_hook=unique)
        self.modern(idx)
        self.legacy(idx)
        return dict(inputs=self.files,rows=self.rows,sets={k:reduce_set(self.rows,v) for k,v in self.groups.items()})


def run():
    out = D/'state/revision_pareto_check_01'
    out.mkdir(exist_ok=False)
    with (out/'journal.jsonl').open('x') as stream:
        def log(status,**details):
            print(json.dumps(dict(status=status,**details)),file=stream,flush=True)
            os.fsync(stream.fileno())
        log('START',code=sha(Path(__file__).read_bytes()),plan=sha((D/'kartochki/REVISION_PARETO.md').read_bytes()))
        try:
            result = Study(log).execute()
            p = out/'pareto.json'
            with p.open('x') as f:
                json.dump(result,f,sort_keys=True,allow_nan=False,separators=(',',':'))
                f.flush()
                os.fsync(f.fileno())
            log('SUCCESS',sha256=sha(p.read_bytes()))
        except BaseException as e:
            log('ERROR',kind=type(e).__name__)
            raise


if __name__=='__main__':
    run()
