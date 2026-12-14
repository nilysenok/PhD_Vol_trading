"""Saved C128 independent archives only, restricted to four primary tables."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from math import fsum, log
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
ARCHIVE = PROJECT/'data/run/diap_c128_independent_01/selected'
OUT = HERE.parent/'state/clock129_check'
BOOKS = ('REF118-S5','REF118-S6','S5-1','S5-2','S6-1')
CLASSES = ('D','E','M','H','M++','M+-','M-+','M--')
TRADE = 'trade_id ticker vhod vyhod rezultat'.split()
TABLES = {'trades':TRADE,'best5_selected':TRADE+['removed'],
          'positions':'ticker vremya position open close div'.split(),'dni':'ticker den net eksp'.split()}
BEGIN,END = pd.Timestamp('2015-01-01'),pd.Timestamp('2021-12-31')
EPS = 2e-12
PLAN = {'kartochki':'ba764a287dd2236707fb4057ad9db6c3d7b7860e36a0fefc0b89a9bdb4b1b3f1',
        'zadaniya':'6b54e2de0ac5d6500fc2fcd7b7562df6dec206ff7a5d55efa74fbcf7a5a43daf'}

def require(ok,why):
    if not ok:
        raise ValueError(why)

def read(root,path,inputs,expected=None):
    f = root/path
    require(f.resolve()==f and root in f.parents,'outside archive')
    b = f.read_bytes()
    sig = sha256(b).hexdigest()
    inputs[str(f.relative_to(root))] = sig
    require(expected is None or sig==expected,'SHA '+str(path))
    return b

def load(root,life,key,inputs):
    start,end = [r for r in life if r.get('name')=='C128:'+key]
    require(start['status']=='START' and end['status']=='SUCCESS','attempt state')
    path = Path(end['manifest'])
    m = json.loads(read(root,path,inputs,end['manifest_sha256']))
    for k in ('attempt_id','run_id','name','provenance_sha256'):
        require(start[k]==end[k]==m[k],'mismatched '+k)
    require(m['run_id']==life[-1]['run_id'],'foreign result')
    artifacts = m['views']['primary']['artifacts']
    tables = {}
    for key,columns in TABLES.items():
        ref = artifacts[key]
        require(Path(ref['path'])==path.parent/'primary'/(key+'.parquet'),'foreign table')
        content = read(root,ref['path'],inputs,ref['sha256'])
        rows = pd.read_parquet(BytesIO(content),columns=columns)
        require(len(rows)==ref['rows'],'table length')
        col = {'dni':'den','positions':'vremya'}.get(key,'vhod')
        require(rows[col].notna().all() and (rows[col]<END).all(),'right boundary')
        tables[key] = rows[rows[col]>=BEGIN].copy()
    return tables

def removed(trades,best):
    require(trades.trade_id.is_unique and trades.trade_id.notna().all(),'duplicate trade')
    n = max(1,round(len(trades)*.05)) if len(trades) else 0
    chosen = trades.sort_values(['rezultat','vhod','ticker'],ascending=[False,True,True],kind='stable').iloc[:n]
    require(best.removed.notna().all() and best.removed.all(),'removed status')
    pd.testing.assert_frame_equal(chosen[TRADE].reset_index(drop=True),best[TRADE].reset_index(drop=True),
                                  check_dtype=False,check_exact=True)
    return set(chosen.trade_id)

def inspect(bars,days,trades):
    times = pd.DatetimeIndex(bars.vremya)
    require(len(times)>0 and times.is_unique and times.is_monotonic_increasing,'bar order')
    x = bars.position.to_numpy(float)
    require(np.isin(x,[0.,1.]).all(),'position')
    prev = np.r_[0.,x[:-1]]
    buys,sales = times[x>prev],times[x<prev]
    require(list(buys)==list(trades.vhod) and list(sales)==list(trades.vyhod.dropna()),'transitions')
    op,cl,div = (bars[k].to_numpy(float) for k in ('open','close','div'))
    prior = np.r_[op[0],cl[:-1]]
    delta = prev*np.log(op/prior)+x*np.log(cl/op)+prev*.87*div-.0005*np.abs(x-prev)
    dates = times.normalize()
    first = np.flatnonzero(~dates.duplicated())
    require(pd.DatetimeIndex(days.index).equals(dates[first]),'financial dates')
    np.testing.assert_allclose(np.add.reduceat(delta,first),days.net,rtol=0,atol=EPS)
    active = np.maximum.reduceat(np.maximum(prev,x),first)>0
    require(np.array_equal(active,days.eksp>0),'active day')
    return {dates[i]:float(prev[i])*(log(float(op[i])/float(prior[i]))+.87*float(div[i])) for i in first}

def reduce_book(name,tables):
    trades,best,bars,days = (tables[k] for k in TABLES)
    drop = removed(trades,best)
    require(days.ticker.nunique()==17 and set(days.ticker)==set(bars.ticker),'ticker coverage')
    matrix = days.pivot(index='den',columns='ticker',values='net').sort_index().fillna(0.)
    groups = {f'{name}/{p}/{q}':[] for p in ('R1','R2') for q in CLASSES}
    total_dd,shares = [],[]
    for t,frame in bars.groupby('ticker'):
        life = trades.loc[trades.ticker==t].sort_values('vhod')
        daily = days.loc[days.ticker==t].set_index('den').sort_index()
        gap = inspect(frame,daily,life)
        curve = matrix[t].cumsum()
        below = curve-curve.cummax()
        trough = below.idxmin()
        peak = curve.loc[:trough].idxmax()
        total_dd.append(float(below.min()))
        active = daily.loc[daily.eksp>0,'net']
        shares.append(int((active>0).sum())/max(1,len(active)))
        covered = set()
        for tr in life.itertuples():
            first = tr.vhod.normalize()
            last = tr.vyhod.normalize() if pd.notna(tr.vyhod) else None
            require(last is None or tr.vhod<tr.vyhod<END,'exit time')
            part = active.loc[first:last]
            require(first in part.index and not covered.intersection(part.index),'overlap')
            require(abs(fsum(part)-tr.rezultat)<=EPS,'trade net')
            covered.update(part.index)
            prefix = name+('/R1/' if first.year<2019 else '/R2/')
            removed_day = tr.trade_id in drop
            for day,net in part.items():
                label = ('D' if last==first else 'E' if day==first else 'M' if day==last else 'H')
                g = gap[day]
                rest = net-g
                require(label not in ('D','E') or not g,'unexpected carry')
                row = [1,int(net>0),int(g>0>=net),int(g<=0<net),int(removed_day),net,g,rest]
                row += [0.]*3 if removed_day else [net,g,rest]
                row += [int(net>0)/len(active)]
                row += [net,g,rest] if peak<day<=trough else [0.]*3
                groups[prefix+label].append(row)
                if label=='M':
                    branch = ('+' if part.iloc[0]>0 else '-')+('+' if g>0 else '-')
                    groups[prefix+'M'+branch].append(row)
        require(covered==set(active.index),'unassigned days')
    result = {}
    for k,rows in groups.items():
        result[k] = [sum(v) if i<5 else fsum(v) for i,v in enumerate(zip(*rows))] if rows else [0]*15
    all_days = [v for k,v in result.items() if len(k.split('/')[-1])==1]
    require(sum(v[0] for v in all_days)==(days.eksp>0).sum(),'days')
    for index,value in [(5,fsum(days.net)),(8,fsum(trades.loc[~trades.trade_id.isin(drop),'rezultat'])),
                        (11,fsum(shares)),(12,fsum(total_dd))]:
        require(abs(fsum(v[index] for v in all_days)-value)<=EPS,'total '+str(index))
    for p in ('R1','R2'):
        head = name+'/'+p+'/'
        for i,v in enumerate(result[head+'M']):
            require(abs(fsum(result[head+q][i] for q in CLASSES[4:])-v)<=EPS,'branch totals')
    return result

def emit(f,status,**fields):
    row = dict(status=status,utc=datetime.now(timezone.utc).isoformat(),**fields)
    print(json.dumps(row,sort_keys=True,allow_nan=False),file=f,flush=True)
    os.fsync(f.fileno())

def run(root,prefix):
    inputs = {}
    with prefix.with_suffix('.jsonl').open('x') as out:
        emit(out,'START')
        try:
            read(PROJECT,Path(__file__).resolve().relative_to(PROJECT),inputs)
            for path,digest in PLAN.items():
                read(PROJECT,f'docs/plany/diap/{path}/C129_CLOCK.md',inputs,digest)
            life = list(map(json.loads,read(root,'lifecycle.jsonl',inputs).splitlines()))
            require(life[-1]['status']=='RUN_SUCCESS','archive incomplete')
            groups = {}
            for name in BOOKS:
                groups.update(reduce_book(name,load(root,life,name,inputs)))
            require(len(groups)==80 and len(inputs)==29,'coverage')
            doc = dict(groups=groups,metadata=dict(sha256=inputs))
            payload = (json.dumps(doc,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
            with prefix.with_suffix('.json').open('xb') as dst:
                dst.write(payload)
                dst.flush()
                os.fsync(dst.fileno())
            emit(out,'SUCCESS',sha256=sha256(payload).hexdigest(),groups=len(groups))
            return groups
        except BaseException as exc:
            emit(out,'ERROR',error=repr(exc),sha256=inputs)
            raise

def example():
    dates = pd.to_datetime(['2018-12-27','2018-12-28','2019-01-03','2019-01-04'])
    bars,days,trades = [],[],[]
    for i in range(17):
        t = f'T{i}'
        prev = 0.
        amount = 0.
        price = 100.
        for j,d in enumerate(dates):
            if i==4 and not j:
                continue
            net,active = 0.,False
            for b in (0,1):
                at = d+pd.Timedelta(hours=11+b)
                op = price
                factor,div,x = 1.,0.,prev
                if i<4 and j==0 and b==1:
                    x,factor = 1.,1.02 if i<2 else .99
                elif i<4 and j==1 and b==0:
                    div = .001
                elif i<4 and j==2 and b==0:
                    op *= (1.01,.99,1.0001,1.)[i]
                    x = 0. if i%2==0 else 1.
                    factor = 1.03 if i%2 else 1.
                elif i<4 and j==2:
                    x = 0.
                elif i==4 and j==3:
                    x = float(not b)
                elif i==5 and j==3 and b==1:
                    x = 1.
                close = op*factor
                bars.append((t,at,x,op,close,div))
                if x>prev:
                    start,amount = at,0.
                v = prev*(log(op/price)+.87*div)+x*log(factor)-.0005*abs(x-prev)
                amount += v
                net += v
                active |= bool(x or prev)
                if x<prev or (j==3 and b==1 and x):
                    trades.append((len(trades),t,start,at if x<prev else pd.NaT,amount))
                price,prev = close,x
            days.append((t,d,net,float(active)))
    tr = pd.DataFrame(trades,columns=TRADE)
    best = tr.nlargest(1,'rezultat').assign(removed=True)
    return dict(trades=tr,best5_selected=best,positions=pd.DataFrame(bars,columns=TABLES['positions']),
                dni=pd.DataFrame(days,columns=TABLES['dni']))

def synthetic(root):
    tables = example()
    for tab,key in [('positions','position'),('dni','net'),('trades','vyhod'),('best5_selected','rezultat')]:
        bad = tables[tab].copy()
        bad.at[0 if tab!='best5_selected' else bad.index[0],key] = BEGIN if key=='vyhod' else 1.
        try:
            reduce_book('test',dict(tables,**{tab:bad}))
        except (ValueError,AssertionError):
            pass
        else:
            raise AssertionError('accepted broken '+tab)
    life = []
    for name in BOOKS:
        folder = root/name/'primary'
        folder.mkdir(parents=True)
        refs = {}
        for label,frame in tables.items():
            dest = folder/(label+'.parquet')
            frame.to_parquet(dest,index=False)
            refs[label] = dict(path=str(dest.relative_to(root)),sha256=sha256(dest.read_bytes()).hexdigest(),
                               rows=len(frame))
        common = dict(name='C128:'+name,run_id='synthetic',attempt_id=name,provenance_sha256='fake')
        m = folder.parent/'manifest.json'
        m.write_text(json.dumps(dict(**common,views={'primary':dict(artifacts=refs)})))
        life.append(dict(**common,status='START'))
        life.append(dict(**common,status='SUCCESS',manifest=str(m.relative_to(root)),
                         manifest_sha256=sha256(m.read_bytes()).hexdigest()))
    life.append(dict(status='RUN_SUCCESS',run_id='synthetic'))
    (root/'lifecycle.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in life))
    g = run(root,root/'ok')
    r = lambda q:g['S5-1/R1/'+q]
    require(r('M')[:5]==[4,3,1,2,1],'carry counts')
    require(all(r(q)[0]==1 for q in CLASSES[4:]),'all signs')
    require(abs(r('M-+')[7]+.0005)<EPS and r('M-+')[12]<0,'sale on open')
    require(abs(r('H')[6]-.00348)<EPS and abs(r('M')[11]-1.)<EPS,'dividend and share')
    require(g['S5-1/R2/D'][0]==1 and g['S5-1/R2/E'][0]==1 and not g['S5-1/R2/M'][0],'right mark')
    try:
        run(root,root/'ok')
    except FileExistsError:
        pass
    else:
        raise AssertionError('reused path')
    dest.write_bytes(b'changed')
    try:
        run(root,root/'bad')
    except ValueError as exc:
        require('SHA' in str(exc),'wrong mutation failure')
    else:
        raise AssertionError('mutation')
    for key,status in [('ok','SUCCESS'),('bad','ERROR')]:
        events = list(map(json.loads,(root/(key+'.jsonl')).read_text().splitlines()))
        require([e['status'] for e in events]==['START',status],'journal')
        if key=='ok':
            require(events[-1]['sha256']==sha256((root/'ok.json').read_bytes()).hexdigest(),'output SHA')
    print('PASS 80 groups, D/E/H/M, all signs, turnover, W5, DD, dates, mark, SHA, immutable')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--generated',action='store_true')
    mode.add_argument('--independent',action='store_true')
    if parser.parse_args().generated:
        with tempfile.TemporaryDirectory() as tmp:
            synthetic(Path(tmp).resolve())
    else:
        run(ARCHIVE,OUT)
