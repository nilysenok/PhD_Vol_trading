"""Independent A orchestration; live sources denied by default, no historical CLI."""
from pathlib import Path
import argparse,json,hashlib
from revision_market_check_reader import Reader,IDS,need
from revision_market_check02 import derive
from revision_market_check_io import publish,append
META=tuple('meta'+str(n) for n in (124,125,126,128))


def run(repo,out,*,pinned=None,allow_live=False,source=None):
    if pinned is None and not allow_live:raise PermissionError('Live revision inputs require a separate explicit GO')
    out=Path(out);states={};metadata=dict(role='independent',stage='A',attempt='02',unit='run',ids=list(IDS),inputs={},ref={},synthetic=pinned is not None,source={} if source is None else source)
    def emit(status,unit):
        if status=='START':need(unit not in states,'Duplicate unit START');states[unit]='START'
        else:need((unit in states and states[unit]=='START') or (status=='NOT_RUN' and unit not in states),'Duplicate/unmatched unit terminal');states[unit]=status
        append(out/'journal.jsonl',dict(unit=unit,status=status))
    def collect():
        reader=Reader(repo,emit,pinned);data={};current=None
        try:
            reader.prepare()
            for i,name in enumerate(IDS):current=name;emit('START',name);data[i]=reader.book(i)
            current=None;result=derive(data)
            for name in IDS:emit('SUCCESS',name)
            metadata['inputs']=dict(reader.inputs);metadata['ref']=reader.reference();metadata['ref_reasons']=dict(reader.ref_reasons);return result
        except BaseException as e:
            target=IDS[e.book_i] if hasattr(e,'book_i') else current
            if target is not None and states.get(target)=='START':emit('INTERRUPTED' if isinstance(e,(KeyboardInterrupt,SystemExit)) else 'ERROR',target)
            for unit in (*META,*IDS):
                if unit not in states:emit('NOT_RUN',unit)
                elif states[unit]=='START':emit('INTERRUPTED',unit)
            raise
    return publish(out,collect,metadata)


def check_freeze(repo,path):
    p=Path(path);value=json.loads(p.read_bytes());need(value['status']=='PASS' and value['synthetic_check']['returncode']==0,'Synthetic source freeze required')
    for key in ('code_sha256','protocol_sha256'):
        for relative,expected in value[key].items():
            target=Path(repo)/relative;need(target.resolve(strict=True)==target and hashlib.sha256(target.read_bytes()).hexdigest()==expected,'Frozen source/protocol changed')
    log=Path(repo)/value['synthetic_check']['log'];need(hashlib.sha256(log.read_bytes()).hexdigest()==value['synthetic_check']['log_sha256'],'Synthetic CHECK log changed')
    return dict(source_freeze=str(p),source_freeze_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),source_git=value['source_git'],code_sha256=value['code_sha256'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--repo',default=str(Path(__file__).resolve().parents[4]));parser.add_argument('--out',required=True);parser.add_argument('--source-proof',required=True);parser.add_argument('--allow-live',action='store_true');args=parser.parse_args()
    if not args.allow_live:raise PermissionError('Historical diagnostic requires separate explicit GO')
    repo=Path(args.repo).resolve(strict=True);source=check_freeze(repo,args.source_proof)
    run(repo,args.out,allow_live=True,source=source)


if __name__=='__main__':main()
