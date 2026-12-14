"""Only pinned metadata and own immutable R books. No trading code imports."""
import ast
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BASE = 'docs/plany/diap/'
REV = '868a784a5166330c5191d071ce0750578fa11947'
A_SHA = '18abb628dc8ca946bfe087d19bb9d9e146e29a9a61e703c9970243d3b3d0fd5c'
B_SHA = '8e1788d4770a63b10493396ad238c80d20e518b16e9a6f011104b5c4f8c126fd'
IDS = ('C124:REF118-S5 C124:REF118-S6 C124:S5-3 C124:S6-3 '
       'C125:S5-2 C125:S6-3 C126:S5-3 C126:S6-2 '
       'C128:S5-1 C128:LOSS-S5 C128:S6-1 C128:ALL-S6').split()
BASKET = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
ROUNDS = (124,125,126,128)
TABLES = 'positions dni rate trades best5_selected events decisions orders ledger'.split()


def need(ok,*msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':')).encode()


def parse(data):
    def unique(pairs):
        d = dict(pairs)
        need(len(d)==len(pairs),'duplicate JSON fields')
        return d
    return json.loads(data,object_pairs_hook=unique)


def read(root,path,expected):
    parts = path.split('/')
    need(all(p not in ('','.','..') for p in parts),'unsafe path',path)
    opts = os.O_RDONLY|os.O_NOFOLLOW
    fd = os.open(root,opts|os.O_DIRECTORY)
    try:
        for component in parts[:-1]:
            child = os.open(component,opts|os.O_DIRECTORY,dir_fd=fd)
            os.close(fd)
            fd = child
        with os.fdopen(os.open(parts[-1],opts|os.O_NONBLOCK,dir_fd=fd),'rb') as f:
            s = os.fstat(f.fileno())
            need(stat.S_ISREG(s.st_mode) and s.st_nlink==1,'not a single regular file',path)
            data = f.read()
    finally:
        os.close(fd)
    need(sha(data)==expected,'sha mismatch',path)
    return data


class Archive:
    def __init__(self,n,hashes):
        need(n in ROUNDS,'foreign round')
        self.n,self.hashes = n,hashes
        self.prefix = f'data/run/diap_c{n}_author_01/selected/'
        evidence = parse(self.fixed('evidence.json'))
        need(evidence['audit']['status']=='PASS','failed saved audit')
        self.ref = evidence['audit']['reference']==['PASS','PASS']
        text = self.fixed('reference.py').decode()
        pins = next(node for node in ast.parse(text).body if isinstance(node,ast.Assign)
                    and getattr(node.targets[0],'id',None)=='PINS')
        self.pins = ast.literal_eval(pins.value)
        self.ref &= all(k in text for k in ("check_exact=key=='positions'","'dni'","'trades'",
                                            "'rate'","'best5_selected'","'best5_ranking'",
                                            "'best5_reduced_days'","atol=2e-12"))
        self.index = evidence['sha256']
        self.prov = parse(self.get('provenance.json'))
        p = self.prov['provenance']
        need(p.get('round')==f'C{n}' and p.get('role')=='author' and
             sha(canonical(p))==self.prov['provenance_sha256'],'provenance')
        self.log = [parse(line) for line in self.get('lifecycle.jsonl').splitlines()]
        need(all(e[k]==self.prov[k] for e in self.log for k in ('run_id','provenance_sha256')),
             'mixed run')
        self.views = {}
        for s in ('S5','S6'):
            self.view(f'C{n}:REF118-'+s)

    def fixed(self,suffix):
        path = BASE+f'krugi/c{self.n}_'+suffix
        expected = sha(subprocess.check_output(['git','show',REV+':'+path],cwd=ROOT))
        self.hashes[path] = expected
        return read(ROOT,path,expected)

    def get(self,name,digest=None):
        path = self.prefix+name
        if digest is None:
            digest = self.index[path]
        need(self.index.get(path,digest)==digest and path not in self.hashes,'bad or repeated path',path)
        self.hashes[path] = digest
        return read(ROOT,path,digest)

    def view(self,key):
        if key not in self.views:
            records = [e for e in self.log if e.get('name')==key]
            need([e['status'] for e in records]==['START','SUCCESS'],'attempts',key)
            start,success = records
            name = success['manifest']
            need(name.endswith('/manifest.json') and
                 self.index[self.prefix+name]==success['manifest_sha256'],'manifest binding')
            obj = parse(self.get(name))
            s = 'S5' if 'S5' in key else 'S6'
            need(obj['name']==key and obj['strategy']==s and set(obj['views'])=={'primary'} and
                 all(obj[k]==start[k]==success[k] for k in ('strategy','attempt_id','run_id',
                                                         'provenance_sha256')),'wrong manifest')
            self.views[key] = obj['views']['primary']['artifacts']
        return self.views[key]

    def comparable(self,first,s):
        return not self.ref_reasons(first,s)

    def ref_reasons(self,first,s):
        a,b = (x.view(f'C{x.n}:REF118-'+s) for x in (self,first))
        reasons = []
        if not (self.ref and first.ref):
            reasons.append('reference_pass_or_contract_missing')
        if self.pins!=first.pins:
            reasons.append('different_c118_pins')
        for k in ('dni','trades','rate','best5_selected'):
            if a[k]['sha256']!=b[k]['sha256']:
                reasons.append('different_sha_'+k)
        return reasons

    def tables(self,i,prices_only=False):
        view = self.view(IDS[i])
        out = {}
        for key in (['positions'] if prices_only else TABLES):
            record = view[key]
            cols = ['ticker','vremya','open','close','position','div'] if prices_only else None
            b = pd.read_parquet(io.BytesIO(self.get(record['path'],record['sha256'])),columns=cols)
            need(len(b)==record['rows'] and list(b)==(cols or record['columns']) and
                 b.columns.is_unique,'saved schema',key)
            need(len(record['columns'])==len(record['dtypes'])==len(set(record['columns'])),
                 'dtype metadata',key)
            types = dict(zip(record['columns'],record['dtypes']))
            need([str(x) for x in b.dtypes]==[types[c] for c in b],'saved dtypes',key)
            out[key] = b
        return out


class Publish:
    def __init__(self,path,units):
        self.path = Path(path)
        self.path.mkdir(exist_ok=False)
        self.units = list(units)
        self.output,self.inputs = {},{}

    def log(self,unit,status,**info):
        with (self.path/'journal.jsonl').open('ab') as stream:
            stream.write(canonical(dict(unit=unit,status=status,**info))+b'\n')
            stream.flush()
            os.fsync(stream.fileno())

    @contextmanager
    def unit(self,name):
        if name!='run':
            self.units.remove(name)
        self.log(name,'START')
        try:
            yield
            if name=='run':
                need(not self.units,'missing units')
        except BaseException as e:
            self.log(name,'INTERRUPTED' if isinstance(e,(KeyboardInterrupt,SystemExit)) else 'ERROR',
                     reason=repr(e)[:800])
            if name=='run':
                for u in self.units:
                    self.log(u,'NOT_RUN')
            raise
        self.log(name,'SUCCESS',**({'manifest_sha256':self.output['manifest.json']} if name=='run' else {}))

    def put(self,name,blob):
        need(shutil.disk_usage(self.path).free>len(blob)+1048576,'physical space')
        with (self.path/name).open('xb') as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        self.output[name] = sha(blob)

    def finish(self,frames,keys,**meta):
        for k,b in frames.items():
            cols = keys[k].split()
            need(not b.duplicated(cols).any() and not b[cols].isna().any().any(),'invalid key',k)
            b = b.sort_values(cols,kind='stable')
            self.put(k+'.parquet',b.to_parquet(index=False,compression='zstd',compression_level=7))
        self.put('manifest.json',canonical(dict(sha256=self.output,inputs=self.inputs,role='author',**meta)))


def archives(pub):
    result = {}
    for n in ROUNDS:
        with pub.unit('meta'+str(n)):
            result[n] = Archive(n,pub.inputs)
    return result


def code(pub,stage):
    cards = {'REVISION_MARKET_A':A_SHA}
    if stage=='B':
        cards['REVISION_COUNTER_B'] = B_SHA
    for name,pin in cards.items():
        path = BASE+'kartochki/'+name+'.md'
        read(ROOT,path,pin)
        pub.inputs[path] = pin
    for pattern in ['revision_market_author*.py','revision_counter_author*.py']:
        for p in HERE.glob(pattern):
            pub.inputs[str(p.relative_to(ROOT))] = sha(p.read_bytes())
