"""One fixed R7, 4da49f22a. Run only after independent admission."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import os
from collections import defaultdict
import pandas as pd
import numpy as np
from model import ANCHORS,KEYS,QUERY,RULES,predict
from report import summarize

DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent))
from run_r2 import HERE,ROOT,KEY,sha
from run_r3 import load_raw

OUT=DIR/'out'
ADMIT=HERE.parent/'checks/r7/ADMISSION.json'
CARD=HERE/'R7.md'
REF=ROOT/'data/regen/gl3v_gibrid/g006/r6/h22.parquet'
VERSION='4da49f22a'
CODE=[CARD]+sorted(DIR.glob('*.py'))+[HERE/f for f in (
    'run_r3.py','cross_r3.py','report_r3.py','run_r2.py','switch_r2.py')]


def gate():
    if sys.argv[1:]!=['--admitted-val2018'] or OUT.exists() or not __debug__:
        raise SystemExit('missing admission or existing output')
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    if branch!='gl3-v-gibrid' or ROOT.name!='PhD_Vol_trading_gl3v_gibrid':
        raise ValueError('worktree')
    card=subprocess.check_output(['git','show',VERSION+':'+str(CARD.relative_to(ROOT))],cwd=ROOT)
    permit=json.loads(ADMIT.read_text())
    if (card!=CARD.read_bytes() or permit['status']!='PASS_VAL2018_OFFLINE'
            or permit['card_sha256']!=sha(CARD)):
        raise ValueError('approval')
    env=dict(os.environ,PYTHONPATH=str(HERE),PYTHONDONTWRITEBYTECODE='1')
    for args in (['-m','pytest','-q','-p','no:cacheprovider','test_model.py','test_report.py'],
                 ['compare.py']):
        subprocess.run([sys.executable,'-B']+args,cwd=DIR,env=env,check=True)
    return sorted(permit['tickers'])


def freeze(p,inputs,names):
    version=[sha(f) for f in CODE+[ADMIT]]
    log=defaultdict(list)
    forecasts=[]
    for q in (2,3,4):
        tau=pd.Timestamp(2018,3*q-2,1)
        known=p.loc[(p.date<tau)&(p.tp<tau)]
        block=p.loc[p.date.dt.quarter.eq(q)]
        queries=block[QUERY].reset_index(drop=True)
        spec=dict(h=22,period='val2018',quarter=q,tau=str(tau.date()),boundary='tp<tau,date<tau',
                  anchors=','.join(ANCHORS),query=','.join(QUERY),card=VERSION)
        raw=json.dumps([spec,version,inputs.sha256.tolist()],sort_keys=True).encode()
        key=hashlib.sha256(raw).hexdigest()
        folder=OUT/key
        folder.mkdir()
        known.to_parquet(folder/'history.parquet',index=False)
        queries.to_parquet(folder/'queries.parquet',index=False)
        pred,stats=predict(p,queries,tau,names)
        altered=p.copy()
        altered.loc[altered.tp>=tau,['rv','F','G','f1','f5','g1','g5']]=np.nan
        for other in (pd.read_parquet(folder/'history.parquet'),altered):
            cmp,cstats=predict(other,queries,tau,names)
            pd.testing.assert_frame_equal(pred,cmp,check_exact=True)
            if stats!=cstats:
                raise ArithmeticError('future dependence')
        if len(pred)!=2*len(queries) or pred.duplicated(KEYS+['anchor']).any():
            raise ValueError('forecast coverage')
        forecasts.append(pred.assign(quarter=q))
        log['prefix'].append(dict(**spec,key=key,known=len(known),n=len(queries),last_tp=known.tp.max()))
        for table,value in stats.items():
            log[table].extend(dict(quarter=q,**r) for r in value)
        print('frozen prefix',q,len(pred),flush=True)
    frozen=pd.concat(forecasts,ignore_index=True)
    frozen.to_csv(OUT/'frozen.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    for r in log['prefix']:
        p.loc[p.date.dt.quarter.eq(r['quarter']),KEY].to_parquet(
            OUT/r['key']/'facts.parquet',index=False)
    rows=frozen.merge(p[KEY],on=KEYS,how='left',validate='many_to_one')
    if rows[KEY].isna().any(axis=None):
        raise ValueError('facts')
    numeric=['lower','upper','a']+[s+'_'+r for s in ('raw','clip') for r in RULES]
    rows.astype({k:float for k in numeric}).to_parquet(OUT/'h22.parquet',index=False)
    return rows,{name:pd.DataFrame(data) for name,data in log.items()}


def audit(rows,inputs):
    # No R6 results until R7 outputs and scores have been frozen.
    mf=pd.read_csv(HERE/'r6/manifest.csv')
    if sha(REF)!=mf.loc[mf.file==str(REF.relative_to(ROOT)),'sha256'].item():
        raise ValueError('R6 checksum')
    pd.testing.assert_frame_equal(inputs,pd.read_csv(HERE/'r6/input.csv'),check_exact=True)
    fields=KEY+['quarter','F','G']
    comp=['a','lower','upper','C','I','raw_C','raw_I']
    prior=pd.read_parquet(REF,columns=fields+comp).sort_values(KEYS).reset_index(drop=True)
    curr=rows[rows.anchor.eq('K14')].sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(curr[fields],prior[fields],check_exact=True)
    compared=curr[['a','lower','upper','clip_V','clip_I','raw_V','raw_I']].to_numpy(dtype=float)
    np.testing.assert_array_equal(compared,prior[comp].to_numpy())
    print('R6 exact shared fields',compared.size,flush=True)


def main():
    names=gate()
    inputs,p=load_raw()
    for prior in ('r3','r4','r5'):
        pd.testing.assert_frame_equal(inputs,pd.read_csv(HERE/prior/'input.csv'),check_exact=True)
    if len(set(names))!=17 or sorted(p.ticker.unique())!=names:
        raise ValueError('roster')
    if p.groupby(p.date.dt.quarter).size().loc[[2,3,4]].tolist()!=[1088,1105,731]:
        raise ValueError('quarter count')
    OUT.mkdir()
    inputs.to_csv(OUT/'input.csv',index=False)
    rows,log=freeze(p,inputs,names)
    for k,data in log.items():
        data.to_csv(OUT/f'{k}.csv',index=False)
    tables=summarize(rows,log['convergence'])
    for k,data in tables.items():
        data.to_csv(OUT/f'{k}.csv',index=False)
    audit(rows,inputs)
    files=sorted([f for f in OUT.rglob('*') if f.is_file()]+[ADMIT,*CODE,HERE/'r6/manifest.csv'])
    pd.DataFrame([dict(file=f.relative_to(ROOT),sha256=sha(f)) for f in files]).to_csv(
        OUT/'manifest.csv',index=False)
    print(tables['hypotheses'].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
