"""Explicit supplemental BOOK-only replay, not an artifact-only check.

No signals, estimators, events, or E.poschitat calls. Only frozen own
positions + identically hashed bounded normalized inputs may be used.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path,value,mode='x'):
    with path.open(mode) as stream:
        stream.write(json.dumps(value,default=str,indent=None if mode=='a' else 2)+'\n');stream.flush();os.fsync(stream.fileno())


def financial_rows(b,p,ticker):
    prev=np.r_[0.,p[:-1]];O=b.open.to_numpy();C=b.close.to_numpy();pc=np.r_[np.nan,C[:-1]]
    gap=np.zeros(len(b));intrabar=np.zeros(len(b));held=prev!=0;active=p!=0
    gap[held]=prev[held]*np.log(O[held]/pc[held]);intrabar[active]=p[active]*np.log(C[active]/O[active])
    div=prev*np.where(prev>0,.87,1)*b['div'].to_numpy() if 'div' in b else np.zeros(len(b))
    turn=np.abs(p-prev);fee=.0005*turn
    return pd.DataFrame(dict(ticker=ticker,vremya=b.vremya,den=b.den,open=O,close=C,previous_close=pc,
        position=p,previous_position=prev,gap=gap,intrabar=intrabar,dividend=div,fee=fee,
        turnover=turn,net=gap+intrabar+div-fee,entry=((p!=0)&(prev==0)).astype(int)))


def daily_and_series(rows):
    p=rows.position.to_numpy();prev=rows.previous_position.to_numpy();g=rows.groupby('den',sort=True)
    day=g[['net','entry','turnover','fee']].sum().rename(columns={'entry':'vhody','turnover':'oborot','fee':'komissiya'})
    average=g.position.apply(lambda x:x.abs().mean());first=g.previous_position.first().abs()
    day['eksp']=np.maximum(average,first);day['ticker']=rows.ticker.iloc[0]
    starts=np.flatnonzero((p!=0)&(prev==0));ends=np.flatnonzero((p==0)&(prev!=0));series=[]
    for k,start in enumerate(starts):
        end=ends[k] if k<len(ends) else len(rows)-1
        series.append(dict(ticker=rows.ticker.iloc[0],entry=rows.vremya.iloc[start],end=rows.vremya.iloc[end],
            endday=rows.den.iloc[end],start_bar=int(start),end_bar=int(end),
            profit=float(rows.net.iloc[start:end+1].sum()),right_mark=k>=len(ends)))
    return day.reset_index(),series


def rank_journal(series):
    window=(pd.Timestamp('2015-01-01'),pd.Timestamp('2021-12-31'))
    eligible=[r for r in series if window[0]<=r['entry']<window[1]]
    ordered=sorted(eligible,key=lambda r:(-r['profit'],r['entry'],r['ticker']))
    k=min(len(ordered),max(1,round(.05*len(ordered)))) if ordered else 0
    journal=[dict(r,rank=n+1,removed=n<k) for n,r in enumerate(ordered)]
    totals={}
    for r in journal[:k]:
        key=(r['ticker'],r['endday']);totals[key]=totals.get(key,0.)+r['profit']
    return journal,totals,k


def replay(name,market,own,out,position_manifest):
    frames=[];trades=[]
    for ticker,b in market['bary'].items():
        path=own/f'{name}_{ticker}_position.npy';assert sha(path)==position_manifest[path.name]
        p=np.load(path,allow_pickle=False);assert len(p)==len(b)
        rows=financial_rows(b,p,ticker);rows.to_parquet(out/f'{name}_{ticker}_bar_book.parquet',index=False)
        day,series=daily_and_series(rows);frames.append(day);trades.extend(series)
    days=pd.concat(frames,ignore_index=True);journal,totals,k=rank_journal(trades)
    days.to_parquet(out/f'{name}_days.parquet',index=False)
    reduced=days.copy();reduced['net']=[v-totals.get((t,d),0.) for t,d,v in reduced[['ticker','den','net']].itertuples(index=False,name=None)]
    reduced.to_parquet(out/f'{name}_without_best5_days.parquet',index=False)
    pd.DataFrame(journal).to_parquet(out/f'{name}_series_ranking.parquet',index=False)
    return days,reduced,k


def load_identical(own,root,out):
    from c103_inputs import load_markets
    from c102_provenance import digest
    for filename in ['source_manifest.json','contract_manifest.json']:
        for name,expected in json.loads((own/filename).read_text()).items():
            assert sha(root/name)==expected,('frozen source changed',name)
    old=json.loads((own/'selected_input_manifest.json').read_text())
    market,_,_,sources=load_markets()
    current=dict(market=digest({k:v for k,v in market.items() if k!='klyuch'}),sources={k:digest(v) for k,v in sources.items()})
    assert current==old,'bounded normalized input differs from first own RUN'
    write_json(out/'identical_input.json',current)
    return market


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--own',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[4];sys.path.insert(0,str(root/'scripts/diap'))
    write_json(out/'RUN_START.json',dict(scope='new bounded-input BOOK-only diagnostic repeat; six frozen position sets; no strategy/model/E recalculation'))
    (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    try:market=load_identical(args.own,root,out)
    except BaseException as error:
        write_json(out/'RUN_ERROR.json',dict(stage='source/input guard',message=str(error)));raise
    import c_pokazateli as P
    positions=json.loads((args.own/'own_calculation_manifest.json').read_text())
    expected=json.loads((args.own/'independent.json').read_text());window=(pd.Timestamp('2015-01-01'),pd.Timestamp('2021-12-30'))
    result={}
    for name in ['S5-1','S5-2','S5-3','S6-1','S6-2','S6-3']:
        write_json(out/'outcomes.jsonl',dict(name=name,status='START',scope='BOOK-only'),mode='a')
        try:
            days,reduced,k=replay(name,market,args.own,out,positions)
            before=P.pokazateli(days,market['stavka'],window,market['bumagi']);after=P.pokazateli(reduced,market['stavka'],window,market['bumagi'])
            for key in P.KLYUCHI:assert np.isclose(before[key],expected[name][key],atol=1e-10,rtol=0),(name,key)
            assert np.isclose(after['sharpe_ew'],expected[name]['without_best5'],atol=1e-10,rtol=0) and k==expected[name]['removed_best5']
            result[name]=dict(without_best5=after['sharpe_ew'],removed_best5=k,main={key:before[key] for key in P.KLYUCHI})
            write_json(out/f'{name}_metrics.json',result[name]);write_json(out/'outcomes.jsonl',dict(name=name,status='SUCCESS'),mode='a')
        except BaseException as error:
            write_json(out/'outcomes.jsonl',dict(name=name,status='ERROR',message=str(error)),mode='a');raise
    write_json(out/'result.json',dict(status='PASS',scope='new BOOK-only money/AUX journal repeat, not artifact-only',centres=result))
    files=list(out.iterdir())
    for path in files:
        if path.is_file():
            with path.open('rb') as stream:os.fsync(stream.fileno())
    write_json(out/'artifact_manifest.json',{p.name:sha(p) for p in files if p.is_file()})
    print('PASS identical bounded inputs, frozen102positions, own book and whole-series AUX journals',flush=True)


if __name__=='__main__':main()
