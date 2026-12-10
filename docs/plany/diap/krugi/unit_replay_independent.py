"""Independent fixed18 replay. Historical main needs explicit parent permit.

Shared: selected loader/unit facts/P definitions and legacy E child paths.
Own: all18 signals/positions, fresh2015, accounting, control cut and W5.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
import uuid

import numpy as np
import pandas as pd
import unit_replay_oracle as O

ROOT=Path(__file__).resolve().parents[4]
BASE=Path(__file__).parent
CEL=ROOT/'docs/plany/diap/cel'
sys.path.insert(0,str(ROOT/'scripts/diap'))
import c_pokazateli as P


def dump(path,value,mode='x'):
    with Path(path).open(mode) as stream:
        stream.write(json.dumps(value,indent=None if mode=='a' else 2,default=str)+'\n')
        stream.flush();os.fsync(stream.fileno())


def append_start(path,rule,attempt,provenance):
    from c100_reproduce import HEADER
    rows=[]
    if path.exists():
        with path.open(newline='') as stream:
            reader=csv.reader(stream)
            if next(reader)!=HEADER:
                raise ValueError('Unexpected independent replay ledger schema')
            rows=list(reader)
    with path.open('a',newline='') as stream:
        writer=csv.writer(stream)
        if not rows and path.stat().st_size==0:
            writer.writerow(HEADER)
        description=f'unit replay independent verification; {rule}; START; attempt_id={attempt}; provenance={provenance}'
        writer.writerow([len(rows)+1,description,*['']*6])
        stream.flush();os.fsync(stream.fileno())


def evaluate(rule,callback,out,cel,provenance):
    attempt=uuid.uuid4().hex;strategy=rule.split(':')[-1][:2]
    ledger=cel/f'prosmotry_unit_replay_C100_102_{strategy}.csv'
    append_start(ledger,rule,attempt,provenance)
    try:
        folder=out/attempt;folder.mkdir()
        result=callback(folder)
        result['_artifact_folder']=str(folder)
        dump(folder/'metrics.json',result)
        dump(out/'outcomes.jsonl',dict(attempt_id=attempt,rule=rule,status='SUCCESS'),mode='a')
        return result
    except BaseException as error:
        dump(out/'outcomes.jsonl',dict(attempt_id=attempt,rule=rule,
            status='INTERRUPTED' if isinstance(error,KeyboardInterrupt) else 'ERROR',
            exception=type(error).__name__,message=str(error),trace=traceback.format_exc()),mode='a')
        raise


def metrics(days,trades,market,strategy):
    a,b=pd.Timestamp('2015-01-01'),pd.Timestamp('2021-12-30')
    base=P.pokazateli(days,market['stavka'],(a,b),market['bumagi'])
    result={k:float(base[k]) for k in P.KLYUCHI}
    rp=P.ryad_portfelya(days,market['stavka'],(a,b),market['bumagi'])
    result['years']={str(y):P.srez_goda(rp,pd.Timestamp(y,1,1),min(b,pd.Timestamp(y,12,31)))['sharpe_ew'] for y in range(2015,2022)}
    for key,window in (('R1',(a,pd.Timestamp('2018-12-31'))),('R2',(pd.Timestamp('2019-01-01'),b))):
        result[key]=P.pokazateli(days,market['stavka'],window,market['bumagi'])['sharpe_ew']
    reduced,k=O.remove_best(days,trades)
    result['without_best5']=P.pokazateli(reduced,market['stavka'],(a,b),market['bumagi'])['sharpe_ew']
    result['removed_best5']=k
    goals={'S5':(1.28,1.8,1.9,57.8),'S6':(2.06,3.7,4.7,61.4)}[strategy]
    keys=('sharpe_ew','dohodnost_pct','prosadka_pct','dolya_pribylnyh_dnej_pct')
    result['deviations']={key:max(0.,((abs(result[key])-goal) if key=='prosadka_pct' else goal-result[key])/goal) for key,goal in zip(keys,goals)}
    result['mera']=max(result['deviations'].values())
    return result


def centre(market,rule,out):
    frames=[];trades=[];hashes={};marks={}
    for ticker,b in market['bary'].items():
        answer=O.positions(b,rule);p=answer['position']
        assert not p[b.vremya<pd.Timestamp('2015-01-01')].any()
        np.save(out/f'{ticker}_position.npy',p)
        np.save(out/f'{ticker}_time.npy',b.vremya.to_numpy())
        hashes[ticker]=hashlib.sha256(p.astype('<f8').tobytes()).hexdigest()
        answer['ledger'].to_parquet(out/f'{ticker}_ledger.parquet',index=False)
        if not rule.startswith('C102:'):
            np.save(out/f'{ticker}_signal.npy',answer['events'],allow_pickle=False)
        dump(out/f'{ticker}_campaigns.json',answer.get('campaigns',[]))
        d,t=O.book(b,p,ticker);frames.append(d)
        if not t.empty:trades.append(t)
        marks[ticker]=dict(timestamp=str(b.vremya.iloc[-1]),lastclose=float(b.close.iloc[-1]),position=float(p[-1]))
    days=pd.concat(frames,ignore_index=True)
    journal=pd.concat(trades,ignore_index=True) if trades else pd.DataFrame(columns=['ticker','vhod','vyhod','rezultat','ves'])
    days.to_parquet(out/'dni.parquet',index=False);journal.to_parquet(out/'sdelki.parquet',index=False)
    result=metrics(days,journal,market,rule.split(':')[1][:2])
    result.update(position_sha256=hashes,right_mark=marks)
    return result


def control(market,strategy,description,out):
    answer=O.control(market,description)
    for ticker,p in answer['positions'].items():
        np.save(out/f'{ticker}_position.npy',p)
        np.save(out/f'{ticker}_time.npy',market['bary'][ticker].vremya.to_numpy())
    for item in answer['components']:
        np.save(out/f"component_{item['component']:02d}_{item['ticker']}.npy",item['position'],allow_pickle=False)
    for key in ('dni','sdelki'):answer[key].to_parquet(out/f'{key}.parquet',index=False)
    result=metrics(answer['dni'],answer['sdelki'],market,strategy)
    result['position_sha256']={t:hashlib.sha256(p.astype('<f8').tobytes()).hexdigest() for t,p in answer['positions'].items()}
    result['reconciliation']=answer['reconciliation']
    result['right_mark']={t:dict(timestamp=str(b.vremya.iloc[-1]),lastclose=float(b.close.iloc[-1]),
        position=float(answer['positions'][t][-1])) for t,b in market['bary'].items()}
    return result


def compare(own,author,author_root):
    """Explicit metric/hash comparison; unresolved schemas fail, never skip."""
    maximum=0.
    for group in ('centres','controls'):
        assert set(own[group])==set(author[group]),(group,'fixed IDs differ')
        for rule,m in own[group].items():
            target=author[group][rule]
            assert m['right_mark']==target['right_mark'],(rule,'right marks differ')
            name=rule if group=='centres' else 'control:'+rule
            other=author_root/author['evaluations'][name]
            folder=Path(m['_artifact_folder'])
            events=pd.read_parquet(other/'events.parquet')
            for ticker,path in events.groupby('ticker',sort=True):
                np.testing.assert_array_equal(np.load(folder/f'{ticker}_position.npy'),path.poz.to_numpy())
                np.testing.assert_array_equal(np.load(folder/f'{ticker}_time.npy'),path.vremya.to_numpy())
                if group=='centres' and not rule.startswith('C102:'):
                    np.testing.assert_array_equal(np.load(folder/f'{ticker}_signal.npy'),np.load(other/ticker/'signal.npy'))
                if group=='centres' and rule.startswith('C102:'):
                    left=pd.read_parquet(folder/f'{ticker}_ledger.parquet')
                    right=pd.read_parquet(other/ticker/'ledger.parquet')
                    for column in ('bar','old_x','x','delta_x','fee'):
                        np.testing.assert_allclose(left[column].to_numpy(float),right[column].to_numpy(float),rtol=0,atol=1e-14)
                    left_c=json.loads((folder/f'{ticker}_campaigns.json').read_text())
                    right_c=json.loads((other/ticker/'campaigns.json').read_text())
                    assert [(x['entry_bar'],x['entry'],x['cap']) for x in left_c]==[(x['entry_bar'],str(x['entry']),str(x['cap'])) for x in right_c]
            for key in ('dni','sdelki'):
                left=pd.read_parquet(folder/f'{key}.parquet')
                right=pd.read_parquet(other/f'{key}.parquet')
                columns=['ticker','den','net','eksp','vhody','oborot','komissiya'] if key=='dni' else ['ticker','vhod','vyhod','rezultat','ves']
                order=['ticker','den'] if key=='dni' else ['ticker','vhod','vyhod','ves','rezultat']
                pd.testing.assert_frame_equal(left[columns].sort_values(order).reset_index(drop=True),
                    right[columns].sort_values(order).reset_index(drop=True),check_dtype=False,rtol=0,atol=1e-12)
            if group=='controls':
                for child in other.glob('component_*'):
                    for path in child.glob('*.npy'):
                        np.testing.assert_array_equal(np.load(folder/f'{child.name}_{path.name}'),np.load(path))
            for key in P.KLYUCHI+['R1','R2','without_best5','removed_best5','mera','years','deviations']:
                pairs=[(m[key],target[key])] if not isinstance(m[key],dict) else [(v,target[key][k]) for k,v in m[key].items()]
                for left,right in pairs:
                    if np.isnan(left) and np.isnan(right):
                        continue
                    delta=abs(left-right);maximum=max(maximum,delta)
                    assert delta<=1e-9,(rule,key,left,right)
    return maximum


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--author',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    if not args.author.is_file() or not (args.author.parent/'inputs.json').is_file():
        raise FileNotFoundError('Author result and selected-input manifest required before market I/O')
    from unit_replay_io import load_market
    from unit_replay_contract import load
    from unit_replay_reproduce import committed_descriptor
    from c103_reproduce import code_dependencies
    from c102_provenance import digest
    contract=load();committed_descriptor()
    market,sources=load_market()
    assert max(b.vremya.max() for b in market['bary'].values())<pd.Timestamp('2021-12-31')
    operations=contract['controls']
    closure=code_dependencies({Path(__file__),BASE/'unit_replay_oracle.py'})
    import pyarrow,numba
    provenance=dict(view='NORMALIZED_REAL2015_STANDARD',adapter_id='unit_replay_independent_v1',
        run_id=uuid.uuid4().hex,rules=O.IDS,contract=contract,
        goal_csv=contract['goal_csv'],
        market=digest(market),sources=sources,pandas_version=pd.__version__,numpy_version=np.__version__,
        pyarrow_version=pyarrow.__version__,numba_version=numba.__version__,
        serialization='schema/index/order pandas hash; position f8 SHA256',
        operations=operations,code={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(closure)})
    dump(args.out/'run_manifest.json',provenance)
    identity=digest(provenance);result=dict(controls={},centres={})
    cel=CEL
    for strategy,op in operations.items():
        result['controls'][strategy]=evaluate('control:'+strategy,lambda folder,s=strategy,o=op:control(market,s,o,folder),args.out,cel,identity)
    for rule in O.IDS:
        result['centres'][rule]=evaluate(rule,lambda folder,r=rule:centre(market,r,folder),args.out,cel,identity)
    dump(args.out/'independent.json',result)
    assert digest(market)==provenance['market'],'Own market mutated'
    assert {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(closure)}==provenance['code'],'Own code changed'
    # Author's answers are inspected only after all own computations finish.
    target=json.loads(args.author.read_text())
    assert json.loads((args.author.parent/'inputs.json').read_text())['selected_inputs_sha256']==sources
    maximum=compare(result,target,args.author.parent)
    dump(args.out/'artifact_manifest.json',{str(p.relative_to(args.out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.out.rglob('*')) if p.is_file()})
    print('PASS independent fixed18 +2 controls; maximum delta',maximum)


if __name__=='__main__':main()
