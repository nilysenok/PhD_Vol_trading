"""Independent R envelope reader. Constructing it performs no input reads."""
import ast,hashlib,io,json,os,stat,subprocess
from pathlib import Path
import pandas as pd
PIN='868a784a5166330c5191d071ce0750578fa11947'
IDS=('C124:REF118-S5','C124:REF118-S6','C124:S5-3','C124:S6-3','C125:S5-2','C125:S6-3','C126:S5-3','C126:S6-2','C128:S5-1','C128:LOSS-S5','C128:S6-1','C128:ALL-S6')
ALLOWED=('positions','dni','rate','trades','best5_selected','events','decisions','orders','ledger')
FINANCIAL=('dni','rate','trades','best5_selected')


def need(ok,message):
    if not ok:raise ValueError(message)


def digest(data):return hashlib.sha256(data).hexdigest()


def canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def pairs(rows):
    value={}
    for key,item in rows:need(key not in value,'Duplicate metadata key');value[key]=item
    return value


def decode(payload):return json.loads(payload,object_pairs_hook=pairs)


def pins(source):
    tree=ast.parse(source.decode('utf-8'));found=[]
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PINS' for t in node.targets):found.append(ast.literal_eval(node.value))
    need(len(found)==1 and set(found[0])=={'author','independent'},'PINS schema');value=found[0]
    need(all(isinstance(v,(tuple,list)) and len(v)==2 and all(isinstance(s,str) and len(s)==64 and all(c in '0123456789abcdef' for c in s) for s in v) for v in value.values()),'PINS binding')
    return {k:tuple(v) for k,v in value.items()}


def reference_checks(source):
    required={'positions','dni','rate','trades','best5_selected','best5_ranking','best5_reduced_days'}
    for node in ast.walk(ast.parse(source.decode('utf-8'))):
        if not isinstance(node,ast.For) or not isinstance(node.target,ast.Name):continue
        try:fields=set(ast.literal_eval(node.iter))
        except (ValueError,TypeError):continue
        if not required<=fields:continue
        for call in ast.walk(node):
            if not isinstance(call,ast.Call) or not isinstance(call.func,ast.Attribute) or call.func.attr!='assert_frame_equal':continue
            values={k.arg:k.value for k in call.keywords};predicate=values.get('check_exact')
            exact=isinstance(predicate,ast.Compare) and isinstance(predicate.left,ast.Name) and predicate.left.id==node.target.id and len(predicate.ops)==1 and isinstance(predicate.ops[0],ast.Eq) and len(predicate.comparators)==1 and isinstance(predicate.comparators[0],ast.Constant) and predicate.comparators[0].value=='positions'
            if exact and isinstance(values.get('rtol'),ast.Constant) and values['rtol'].value==0 and isinstance(values.get('atol'),ast.Constant) and values['atol'].value==2e-12:return True
    return False


def run_path(root,fragment):
    p=Path(fragment);need(isinstance(fragment,str) and not p.is_absolute() and '..' not in p.parts and str(p)==fragment,'Selected path escape')
    relative=str(Path(root)/p);need(relative.startswith(root+'/'),'Selected boundary');return relative


class Reader:
    def __init__(self,repo,emit,pinned=None):
        self.repo=Path(repo).resolve(strict=True);self.emit=emit;self.pinned=pinned;self.inputs={};self.meta={};self.cached={};self.loaded=set();self.role='independent'

    def blob(self,path):
        return self.pinned[path] if self.pinned is not None else subprocess.check_output(['git','show',PIN+':'+path],cwd=self.repo)

    def read(self,relative,expected=None):
        r=Path(relative);need(not r.is_absolute() and '..' not in r.parts,'Source path escape');p=self.repo/r
        need(p.resolve(strict=True)==p and stat.S_ISREG(p.lstat().st_mode) and p.stat().st_nlink==1,'Linked/nonregular source')
        fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
        with os.fdopen(fd,'rb') as f:
            before=os.fstat(f.fileno());need(os.path.samestat(before,p.lstat()),'Source replacement');data=f.read();after=os.fstat(f.fileno())
        need((before.st_ino,before.st_dev,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_dev,after.st_size,after.st_mtime_ns),'Source changed during read')
        actual=digest(data);need(expected is None or actual==expected,'Source SHA mismatch');need(relative not in self.inputs,'Source reread');self.inputs[relative]=actual;return data

    def bound(self,relative,source):
        need(relative in source,'Missing evidence SHA');return self.read(relative,source[relative])

    def manifest(self,n,name):
        if name in self.cached:return self.cached[name]
        meta=self.meta[n];events=meta['events'];starts=[r for r in events if r['status']=='START' and r['name']==name];success=[r for r in events if r['status']=='SUCCESS' and r['name']==name]
        terminals=[r for r in events if r['status'] in ('SUCCESS','ERROR','INTERRUPTED') and r['name']==name]
        need(len(starts)==len(success)==len(terminals)==1 and starts[0]['attempt_id']==success[0]['attempt_id'],'Expected one exact START/SUCCESS');e=success[0]
        need(events.index(starts[0])<events.index(e),'Terminal before START')
        need(e['run_id']==meta['run_id'] and e['provenance_sha256']==meta['provenance_sha'],'Lifecycle provenance binding')
        relative=run_path(meta['root'],e['manifest']);data=self.bound(relative,meta['sha']);need(digest(data)==e['manifest_sha256'],'Manifest lifecycle SHA');m=decode(data)
        strategy='S5' if name.endswith('S5') or ':S5-' in name else 'S6'
        need(m['name']==name and m['attempt_id']==e['attempt_id'] and m['run_id']==meta['run_id'] and m['provenance_sha256']==meta['provenance_sha'] and m['strategy']==strategy and e['strategy']==strategy and starts[0]['strategy']==strategy,'Manifest crossbinding')
        need('primary' in m['views'],'Missing primary');view=m['views']['primary'];need(view['metadata']['policy_id']==name,'Policy binding');self.cached[name]=view;return view

    def metadata(self,n):
        unit='meta'+str(n);self.emit('START',unit)
        try:
            prefix='docs/plany/diap/krugi/';evidence=prefix+f'c{n}_evidence.json';reference=prefix+f'c{n}_reference.py'
            e=decode(self.read(evidence,digest(self.blob(evidence))));source=self.read(reference,digest(self.blob(reference)))
            need(e['audit']['status']=='PASS' and e['audit']['reference']==['PASS','PASS'],'Published reference PASS missing');sha=e['sha256'];need(isinstance(sha,dict),'Evidence SHA map')
            root=f'data/run/diap_c{n}_independent_01/selected';p=decode(self.bound(root+'/provenance.json',sha));d=p['provenance'];actual=digest(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
            need(p['provenance_sha256']==actual and d['role']=='independent' and d['round']=='C'+str(n),'Provenance role/round')
            journal=self.bound(root+'/lifecycle.jsonl',sha);events=[decode(row) for row in journal.splitlines()]
            need(all(r['run_id']==p['run_id'] and r['provenance_sha256']==actual for r in events),'Lifecycle envelope')
            self.meta[n]=dict(root=root,sha=sha,events=events,run_id=p['run_id'],provenance_sha=actual,pins=pins(source),checks=reference_checks(source))
            for s in ('S5','S6'):self.manifest(n,f'C{n}:REF118-'+s)
            self.emit('SUCCESS',unit)
        except BaseException as e:self.emit('INTERRUPTED' if isinstance(e,(KeyboardInterrupt,SystemExit)) else 'ERROR',unit);raise

    def prepare(self):
        for n in (124,125,126,128):self.metadata(n)

    def book(self,i):
        need(i not in self.loaded,'Repeated book read');name=IDS[i];n=int(name[1:4]);view=self.manifest(n,name);out={}
        for key in ALLOWED:
            record=view['artifacts'][key];relative=run_path(self.meta[n]['root'],record['path'])
            data=self.read(relative,record['sha256'])
            if relative in self.meta[n]['sha']:need(digest(data)==self.meta[n]['sha'][relative],'Artifact evidence SHA')
            f=pd.read_parquet(io.BytesIO(data));need(len(f)==record['rows'] and list(f)==record['columns'] and [str(d) for d in f.dtypes]==record['dtypes'],'Artifact schema/rows');out[key]=f
        self.loaded.add(i);return out

    def reference(self):
        flags={};self.ref_reasons={}
        for n in (124,125,126,128):
            for s in ('S5','S6'):
                own=self.cached[f'C{n}:REF118-'+s];base=self.cached['C124:REF118-'+s];reasons=[]
                if not self.meta[n]['checks'] or not self.meta[124]['checks']:reasons.append('reference_module_checks_unverified')
                if self.meta[n]['pins']!=self.meta[124]['pins']:reasons.append('PINS_differ')
                bad=[k for k in FINANCIAL if own['artifacts'][k]['sha256']!=base['artifacts'][k]['sha256']]
                if bad:reasons.append('artifact_byte_sha_differ:'+','.join(bad))
                key=f'{n}:{s}';flags[key]=not reasons
                if reasons:self.ref_reasons[key]=';'.join(reasons)
        return flags
