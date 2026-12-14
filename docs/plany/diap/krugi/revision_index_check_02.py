"""Independent index02: retain damaged record counts, never infer missing values."""
import argparse,csv,json,subprocess,tempfile
from datetime import datetime,timezone
from pathlib import Path
import revision_index_check as strict
BASE=strict.BASE
GIT='868a784a5'


def count(payload):
    stream=strict.rows(payload);head=next(stream);strict.header(head)
    if tuple(head)!=strict.HEADER:return None,[]
    idx=[head.index(k) for k in strict.METRICS];total=complete=0;bad=[]
    for number,row in enumerate(stream,2):
        if not row:continue
        total+=1
        if len(row)!=len(head):bad.append([number,len(row)]);continue
        complete+=int(all(strict.finite(row[j]) for j in idx))
    return [total,complete],bad


def inventory(base,registry_sha=strict.REGISTRY_SHA,json_paths=strict.JSON_PATHS):
    result=dict(csv={},registry={},json={},malformed={},unreadable=[])
    try:
        payload=strict.read(base,'cel/reestr.csv');strict.need(strict.sha(payload)==registry_sha,'Registry SHA mismatch');result['registry']=strict.count_csv(payload,True)
    except BaseException as e:e.index_path='cel/reestr.csv';raise
    for name in sorted(p.name for p in (base/'cel').iterdir() if strict.NAME.fullmatch(p.name)):
        try:
            payload=strict.csv_payload(base,name)
            if payload is None:result['csv'][name]=None;continue
            counts,bad=count(payload);result['csv'][name]=[strict.sha(payload),*counts]
            if bad:result['malformed'][name]=bad
        except (csv.Error,UnicodeDecodeError):result['csv'][name]=None;result['unreadable'].append(name)
        except BaseException as e:e.index_path='cel/'+name;raise
    for path in json_paths:
        try:result['json'][path]=strict.json_index(strict.read(base,path))
        except BaseException as e:e.index_path=path;raise
    return result


def synthetic():
    tests=[];head=','.join(strict.HEADER)+'\n';good='1,ignored,1,2,3,4,5,6\n';torn='2,ignored,3\n';emptyfields=',,,,,,,\n'
    data=(head+good+'\n'+torn+good+emptyfields).encode();strict.need(count(data)==([4,2],[[4,3]]),'Torn record ordinal/count');tests.append('torn count ordinal incl blank')
    strict.need(count((head+'x,y,1,2,3,4,5,6,extra\n').encode())==([1,0],[[2,9]]),'Long record');tests.append('extra fields never complete')
    strict.need(count(b'bad,header\n')==(None,[]),'Wrong header');tests.append('wrong header')
    registry=('krug,strategiya,'+','.join(strict.METRICS)+'\nC1,S5,1,2,3,4\n').encode()
    with tempfile.TemporaryDirectory(prefix='revision_index02_synthetic_') as folder:
        base=Path(folder).resolve();(base/'cel').mkdir();(base/'cel/reestr.csv').write_bytes(registry)
        files={'prosmotry_c1_S5.csv':data,'prosmotry_c2_S5.csv':(head+torn+'1,"unfinished\n').encode(),'prosmotry_c3_S6.csv':head.encode()+b'\xff\n','prosmotry_c4_S6.csv':b'wrong,header\n\xff'}
        for name,payload in files.items():(base/'cel'/name).write_bytes(payload)
        value=inventory(base,strict.sha(registry),());strict.need(value['malformed']=={'prosmotry_c1_S5.csv':[[4,3]]},'Unreadable must discard malformed');tests.append('unreadable discards partial malformed')
        strict.need(value['unreadable']==['prosmotry_c2_S5.csv','prosmotry_c3_S6.csv'],'Unreadable sorted syntax/encoding');tests.append('unreadable syntax/UTF8')
        strict.need(value['csv']['prosmotry_c1_S5.csv']==[strict.sha(data),4,2] and all(value['csv'][k] is None for k in files if 'c1_' not in k),'CSV exact result');tests.append('SHA and only allowed values')
        (base/'cel/reestr.csv').write_bytes(registry+b'C2,S5,1\n')
        try:inventory(base,strict.sha(registry+b'C2,S5,1\n'),())
        except ValueError:tests.append('registry remains strict')
        else:raise AssertionError('Registry malformed accepted')
    prior=strict.synthetic();strict.need(prior['status']=='PASS','Frozen strict synthetic');tests+=['strict01:'+name for name in prior['tests']]
    return dict(status='PASS',checks=len(tests),tests=tests,history_reads=0)


def bindings():return dict(source_sha256=strict.sha(Path(__file__).read_bytes()),strict01_sha256=strict.sha(Path(strict.__file__).read_bytes()))


def run():
    proof_path=BASE/'state/revision_index_check_02_synthetic.json';proof=json.loads(proof_path.read_bytes());strict.need(proof['status']=='PASS' and all(proof[k]==v for k,v in bindings().items()),'Stale synthetic proof02')
    out=BASE/'state/revision_index_check_02';out.mkdir(exist_ok=False);strict.syncdir(out.parent)
    strict.log(out/'journal.jsonl',dict(status='START',utc=datetime.now(timezone.utc).isoformat(),source_git=proof['source_git'],protocol_sha256=proof['protocol_sha256'],synthetic_sha256=strict.sha(proof_path.read_bytes()),**bindings()))
    try:
        result=inventory(BASE.resolve(strict=True));strict.save(out/'index.json',result)
        strict.log(out/'journal.jsonl',dict(status='SUCCESS',index_sha256=strict.sha((out/'index.json').read_bytes()),coverage=strict.round_coverage(result),csv_files=len(result['csv']),json_files=len(result['json']),malformed_files=len(result['malformed']),unreadable=len(result['unreadable']),utc=datetime.now(timezone.utc).isoformat()));return {'status':'SUCCESS'}
    except BaseException as e:
        strict.log(out/'journal.jsonl',dict(status='ERROR',type=type(e).__name__,path=getattr(e,'index_path','metadata'),reason='Index02 rejected permitted input; no values disclosed',utc=datetime.now(timezone.utc).isoformat()));raise RuntimeError('Index02 failed; ERROR preserved, no repeat') from None


def main():
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--synthetic',action='store_true');mode.add_argument('--run',action='store_true');a=p.parse_args()
    if a.synthetic:
        value=synthetic();value.update(bindings(),source_git=subprocess.check_output(['git','rev-parse',GIT],cwd=BASE).decode().strip(),protocol_sha256=strict.sha(subprocess.check_output(['git','show',GIT+':docs/plany/diap/kartochki/REVISION_INDEX_02.md'],cwd=BASE)))
        strict.save(BASE/'state/revision_index_check_02_synthetic.json',value);print(strict.canonical(value))
    else:print(strict.canonical(run()))


if __name__=='__main__':main()
