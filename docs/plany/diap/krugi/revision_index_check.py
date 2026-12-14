"""Strict independent metadata index v01; no financial or strategy imports."""
import argparse,csv,hashlib,io,json,math,os,re,stat,subprocess,tempfile
from datetime import datetime,timezone
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
GIT='f8255e54b'
REGISTRY_SHA='855b464be0a7b043ef1cf9acc30aee61c16602b681806c2769d8a510fbf26dea'
METRICS=('R_sharpe_ew','R_dohodnost_pct','R_prosadka_pct','R_dolya_pribylnyh_dnej_pct')
HEADER=('n','opisanie_ili_pravilo','R_sharpe_ew','R1_sharpe_ew','R2_sharpe_ew','R_dohodnost_pct','R_prosadka_pct','R_dolya_pribylnyh_dnej_pct')
NAME=re.compile(r'prosmotry_(?:c[0-9]+[a-z0-9_]*|unit_replay_C100_102|r39_author|r39_independent|s5_1734_frozen_R|s5_1734_frozen_R_independent|legacy_check_bound_20261211)_S[56]\.csv')
ID=re.compile(r'[a-zA-Z0-9_:./-]+')
NUMBER=re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?')
JSON_PATHS=('state/retro_detail.json','state/retro_check.json','state/retro_check_slices.json')+tuple(f'state/analiz{n}_author_01/analysis.json' for n in (124,125,126,128))+tuple('state/analiz'+str(n)+'_check'+('_02' if n==124 else '')+s+'.json' for n in (124,125,126,128) for s in ('','_details'))+tuple(f'krugi/c{n}_evidence.json' for n in (124,125,126,128))


def need(ok,message):
    if not ok:raise ValueError(message)


def canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def sha(value):return hashlib.sha256(value).hexdigest()


def syncdir(path):
    fd=os.open(path,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


def save(path,value):
    with Path(path).open('xb') as f:f.write((canonical(value)+'\n').encode());f.flush();os.fsync(f.fileno())
    syncdir(Path(path).parent)


def log(path,value):
    with Path(path).open('ab') as f:f.write((canonical(value)+'\n').encode());f.flush();os.fsync(f.fileno())
    syncdir(Path(path).parent)


def checked(base,relative):
    p=Path(relative);need(not p.is_absolute() and '..' not in p.parts,'Noncanonical path');p=base/p
    need(p.resolve(strict=True)==p and stat.S_ISREG(p.lstat().st_mode),'Not an ordinary in-tree file');return p


def read(base,relative):
    path=checked(base,relative);fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd,'rb') as f:
        before=os.fstat(f.fileno());need(os.path.samestat(before,path.lstat()),'Changed read path');data=f.read();after=os.fstat(f.fileno())
    need((before.st_ino,before.st_dev,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_dev,after.st_size,after.st_mtime_ns),'Changed input during read');return data


def rows(payload):return csv.reader(io.StringIO(payload.decode('utf-8'),newline=''),delimiter=',',strict=True)


def header(row):need(len(row)==len(set(row)),'Duplicate CSV header')


def finite(value):
    value=value.strip()
    return bool(NUMBER.fullmatch(value) and math.isfinite(float(value)))


def count_csv(payload,registry=False):
    stream=rows(payload);head=next(stream);header(head)
    if not registry and tuple(head)!=HEADER:return None
    required=('krug','strategiya')+METRICS if registry else METRICS;need(all(k in head for k in required),'Missing required CSV columns');idx={k:head.index(k) for k in required};result={} if registry else [0,0]
    for row in stream:
        if not row:continue
        need(len(row)==len(head),'CSV field count differs')
        if registry:
            strategy=row[idx['strategiya']]
            if strategy not in ('S5','S6'):continue
            krug=row[idx['krug']];need(ID.fullmatch(krug) is not None,'Non-ID registry key');target=result.setdefault(krug+'/'+strategy,[0,0])
        else:target=result
        target[0]+=1;target[1]+=int(all(finite(row[idx[k]]) for k in METRICS))
    return result


def no_duplicates(pairs):
    out={}
    for key,value in pairs:need(key not in out,'Duplicate JSON key');out[key]=value
    return out


def json_index(payload):
    value=json.loads(payload,object_pairs_hook=no_duplicates);need(isinstance(value,dict),'Expected JSON object')
    need(all(isinstance(k,str) and ID.fullmatch(k) for k in value),'Non-ID JSON schema key');return [sha(payload),len(payload),sorted(value)]


def csv_payload(base,name):
    path=checked(base,'cel/'+name)
    with path.open('rb') as f:
        before=os.fstat(f.fileno());first=f.readline();parsed=list(rows(first));need(len(parsed)==1,'CSV header shape');header(parsed[0])
        if tuple(parsed[0])!=HEADER:return None
        data=first+f.read();after=os.fstat(f.fileno())
    need((before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns),'Changed CSV during read');return data


def inventory(base,registry_sha=REGISTRY_SHA,json_paths=JSON_PATHS):
    result=dict(csv={},registry={},json={});payload=read(base,'cel/reestr.csv');need(sha(payload)==registry_sha,'Registry SHA mismatch');result['registry']=count_csv(payload,True)
    names=sorted(p.name for p in (base/'cel').iterdir() if NAME.fullmatch(p.name))
    for name in names:
        payload=csv_payload(base,name);result['csv'][name]=None if payload is None else [sha(payload),*count_csv(payload)]
    for path in json_paths:result['json'][path]=json_index(read(base,path))
    return result


def round_coverage(index):
    found={int(m.group(1)) for name in index['csv'] if (m:=re.match(r'prosmotry_c([0-9]+)',name))}
    return dict(observed=sorted(found),missing_between_1_and_observed_max=[n for n in range(1,max(found,default=0)+1) if n not in found],presence_does_not_assert_completeness=True)


def synthetic():
    tests=[];blank='\n';head=','.join(HEADER)+'\n';good='1,ignored,1,2,3,4,5,6\n';bad='2,ignored,nan,2,3,4,5,6\n'
    need(count_csv((head+blank+good+bad).encode())==[2,1],'CSV synthetic counts');tests.append('CSV counts finite/blank')
    need(count_csv(b'n,other\nnever,parse,body') is None,'Wrong header not traversed');tests.append('header refusal')
    for data in ((head+'1,x,1\n').encode(),b'n,n\n',b'{"a":1,"a":2}',b'{"a":{"b":1,"b":2}}'):
        try:json_index(data) if data.startswith(b'{') else count_csv(data)
        except (ValueError,csv.Error):tests.append('strict malformed rejection')
        else:raise AssertionError('Accepted malformed input')
    need(not finite('inf') and not finite('1_0') and finite('1.2e-3') and not finite('1,2'),'Number syntax');tests.append('numeric syntax')
    registry=('krug,strategiya,'+','.join(METRICS)+',unused\nC1,S5,1,2,3,4,ignored\nC1,S5,1,nan,3,4,ignored\nC1,S1,1,2,3,4,ignored\n').encode()
    need(count_csv(registry,True)=={'C1/S5':[2,1]},'Registry projection');tests.append('registry projection duplicates retained')
    with tempfile.TemporaryDirectory(prefix='revision_index_synthetic_') as folder:
        base=Path(folder).resolve();(base/'cel').mkdir();(base/'cel/reestr.csv').write_bytes(registry);(base/'cel/prosmotry_c1_S5.csv').write_text(head+good);(base/'cel/prosmotry_bad_S5.csv').write_bytes(b'never read');(base/'meta.json').write_text('{"ID":1}')
        value=inventory(base,sha(registry),('meta.json',));need(value['csv']=={'prosmotry_c1_S5.csv':[sha((head+good).encode()),1,1]},'Exact filename allowlist');tests.append('exact path and digest index')
        for path in ('../outside','/absolute'):
            try:read(base,path)
            except ValueError:tests.append('path guard')
            else:raise AssertionError('Accepted unsafe path')
        (base/'alias').symlink_to(base/'meta.json')
        try:read(base,'alias')
        except ValueError:tests.append('symlink rejection')
        else:raise AssertionError('Accepted link')
        try:inventory(base,'0'*64,())
        except ValueError:tests.append('registry SHA guard')
        else:raise AssertionError('Accepted SHA')
        target=base/'immutable';save(target,{'a':1})
        try:save(target,{'a':2})
        except FileExistsError:tests.append('no overwrite')
        else:raise AssertionError('Overwritten')
    return dict(status='PASS',checks=len(tests),tests=tests,history_reads=0)


def run():
    proof=json.loads((BASE/'state/revision_index_check_synthetic.json').read_bytes());code=sha(Path(__file__).read_bytes());need(proof['status']=='PASS' and proof['source_sha256']==code,'Stale synthetic proof')
    out=BASE/'state/revision_index_check_01';out.mkdir(exist_ok=False);syncdir(out.parent)
    start=dict(status='START',utc=datetime.now(timezone.utc).isoformat(),source_git=proof['source_git'],source_sha256=code,protocol_sha256=proof['protocol_sha256'],synthetic_sha256=sha((BASE/'state/revision_index_check_synthetic.json').read_bytes()))
    log(out/'journal.jsonl',start)
    try:
        result=inventory(BASE.resolve(strict=True));save(out/'index.json',result)
        log(out/'journal.jsonl',dict(status='SUCCESS',index_sha256=sha((out/'index.json').read_bytes()),coverage=round_coverage(result),csv_files=len(result['csv']),json_files=len(result['json']),utc=datetime.now(timezone.utc).isoformat()));return {'status':'SUCCESS'}
    except BaseException as e:
        log(out/'journal.jsonl',dict(status='ERROR',type=type(e).__name__,reason='Strict index pass rejected input; no field values disclosed',utc=datetime.now(timezone.utc).isoformat()));raise RuntimeError('Strict index pass failed; preserved ERROR, no retry') from None


def main():
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--synthetic',action='store_true');mode.add_argument('--run',action='store_true');a=p.parse_args()
    if a.synthetic:
        value=synthetic();value.update(source_sha256=sha(Path(__file__).read_bytes()),source_git=subprocess.check_output(['git','rev-parse',GIT],cwd=BASE).decode().strip(),protocol_sha256=sha(subprocess.check_output(['git','show',GIT+':docs/plany/diap/kartochki/REVISION_INDEX.md'],cwd=BASE)))
        save(BASE/'state/revision_index_check_synthetic.json',value);print(canonical(value))
    else:print(canonical(run()))


if __name__=='__main__':main()
