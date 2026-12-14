"""B run boundary: requires own A+comparison SHA, live disabled without explicit GO."""
from pathlib import Path
import argparse,json,math
from revision_market_check_reader import IDS
from revision_market_check_core import need,close
from revision_counter_check_io import publish,append
from revision_market_check_run import check_freeze
from revision_counter_check_reader import Reader,market_A
from revision_counter_check_rank import ranking,contrasts,PAIRS
from revision_counter_check_money import costs,openings
from revision_counter_check import publication,validate
META=tuple('meta'+str(n) for n in (124,125,126,128))


def run(repo,out,A_root,A_sha,compare,compare_sha,*,pinned=None,allow_live=False,source=None):
    if pinned is None and not allow_live:raise PermissionError('B historical diagnostic requires a separate GO after compared A')
    out=Path(out);states={};units=[*META,*[f'B{b}/{i}' for b in (1,2,3) for i in range(12)],*[f'pair/{a}/{b}' for a,b in PAIRS]]
    metadata=dict(role='independent',stage='B',unit='run',ids=list(IDS),inputs={'market_A_manifest':A_sha,'market_A_compare':compare_sha},ref={},synthetic=pinned is not None,source={} if source is None else source,target_bytes=5000000)
    def emit(status,unit):
        if status=='START':need(unit not in states,'Duplicate B START');states[unit]='START'
        else:need((unit in states and states[unit]=='START') or (status=='NOT_RUN' and unit not in states),'Duplicate/unmatched B terminal');states[unit]=status
        append(out/'journal.jsonl',dict(unit=unit,status=status))
    class Positions:
        def __getitem__(self,i):emit('START',f'B3/{i}');return reader.book(i)
    reader=None
    def collect():
        nonlocal reader
        try:
            for b in (1,2):
                for i in range(12):emit('START',f'B{b}/{i}')
            for a,b in PAIRS:emit('START',f'pair/{a}/{b}')
            inputs,A_manifest=market_A(A_root,A_sha,compare,compare_sha);reader=Reader(repo,emit,A_manifest['inputs'],pinned);reader.prepare();D,T,F=(inputs[k] for k in ('D','T','F'))
            u,s,ranks=ranking(T)
            for i in range(12):emit('SUCCESS',f'B1/{i}')
            c=costs(D)
            for i in range(12):emit('SUCCESS',f'B2/{i}')
            v,w,pairs=contrasts(T,F,ranks,A_manifest['ref']);validate(s,v,pairs)
            for a,b in PAIRS:emit('SUCCESS',f'pair/{a}/{b}')
            o=openings(T,F,Positions(),on_book=lambda i:emit('SUCCESS',f'B3/{i}'))
            metadata['inputs'].update(reader.inputs);metadata['ref']=dict(A_manifest['ref']);metadata['market_A_bytes']=sum(p.stat().st_size for p in Path(A_root).iterdir() if p.is_file());metadata['ref_reasons']=A_manifest.get('ref_reasons',{})
            result={name:publication(name,f) for name,f in dict(U=u,S=s,V=v,W=w,C=c,O=o).items()};result['V'].attrs['pairs']=pairs;return result
        except BaseException as e:
            active=[u for u in units if states.get(u)=='START'];target=next((u for u in active if u.startswith('B3/')),None)
            if target is not None:emit('INTERRUPTED' if isinstance(e,(KeyboardInterrupt,SystemExit)) else 'ERROR',target)
            for unit in units:
                if unit not in states:emit('NOT_RUN',unit)
                elif states[unit]=='START':emit('INTERRUPTED',unit)
            raise
    return publish(out,collect,metadata)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',default=str(Path(__file__).resolve().parents[4]));p.add_argument('--out',required=True);p.add_argument('--source-proof',required=True);p.add_argument('--market-A',required=True);p.add_argument('--market-A-sha',required=True);p.add_argument('--market-A-compare',required=True);p.add_argument('--market-A-compare-sha',required=True);p.add_argument('--allow-live',action='store_true');a=p.parse_args()
    if not a.allow_live:raise PermissionError('B needs separate explicit GO')
    source=check_freeze(Path(a.repo).resolve(),a.source_proof);run(a.repo,a.out,a.market_A,a.market_A_sha,a.market_A_compare,a.market_A_compare_sha,allow_live=True,source=source)


if __name__=='__main__':main()
