"""Post-RUN saved-table C105 comparison; no loader/E/model/book imports."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def same_object(a,b):
    if isinstance(a,str) and isinstance(b,str) and a.startswith(('[','{')) and b.startswith(('[','{')):
        return same_object(json.loads(a),json.loads(b))
    if isinstance(a,dict) and isinstance(b,dict):
        return set(a)==set(b) and all(same_object(a[k],b[k]) for k in a)
    if isinstance(a,list) and isinstance(b,list):
        return len(a)==len(b) and all(same_object(x,y) for x,y in zip(a,b))
    if isinstance(a,(float,int)) and isinstance(b,(float,int)):
        return bool(np.isclose(a,b,rtol=0,atol=1e-10,equal_nan=True))
    return a==b


def frame(a,b,keys,columns):
    if a.empty or b.empty:
        assert len(a)==len(b)
        return dict(rows=len(a),maximum=0.)
    a = a.sort_values(keys).reset_index(drop=True);b = b.sort_values(keys).reset_index(drop=True)
    assert not a.duplicated(keys).any() and not b.duplicated(keys).any(),keys
    assert len(a)==len(b),(len(a),len(b),keys)
    maximum = 0.
    for column in keys+columns:
        x,y = a[column],b[column]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xx,yy = x.to_numpy(float),y.to_numpy(float)
            assert np.allclose(xx,yy,rtol=0,atol=1e-10,equal_nan=True),column
            finite = np.isfinite(xx)&np.isfinite(yy)
            if finite.any():maximum=max(maximum,float(np.max(np.abs(xx[finite]-yy[finite]))))
        elif pd.api.types.is_datetime64_any_dtype(x) or pd.api.types.is_datetime64_any_dtype(y):
            assert pd.DatetimeIndex(x).equals(pd.DatetimeIndex(y)),column
        else:
            assert all(same_object(aa,bb) for aa,bb in zip(x.fillna('__NULL__'),y.fillna('__NULL__'))),column
    return dict(rows=len(a),maximum=maximum)


def own_tables(own,name,key,tickers):
    rows = []
    for ticker in tickers:
        p = own/name/f'{ticker}_{key}.parquet'
        item = pd.read_parquet(p)
        item.insert(0,'ticker',ticker);rows.append(item)
    return pd.concat(rows,ignore_index=True)


def hourly_guard_domain(a,b):
    """The guard is comparable only after both four-hour J values exist.

    Author records three-hour W/F/B before J; own records that entire bundle
    only when J exists. Never waive a potential/ready difference or a guard
    difference at a defined J, and never permit one-sided J availability.
    """
    keys=['ticker','bar']
    a=a.sort_values(keys).reset_index(drop=True);b=b.sort_values(keys).reset_index(drop=True)
    assert len(a)==len(b) and a[keys].equals(b[keys]), 'guard-domain row identity'
    for key in ('ready','potential'):
        assert np.array_equal(a[key].to_numpy(),b[key].to_numpy()),key
    aj,bj=a.J.to_numpy(float),b.J.to_numpy(float)
    assert np.array_equal(np.isnan(aj),np.isnan(bj)), 'one-sided J undefined'
    differing=a.guard.to_numpy()!=b.guard.to_numpy()
    allowed=np.isnan(aj)&np.isnan(bj)&~a.potential.to_numpy(bool)&~b.potential.to_numpy(bool)
    assert not (differing&~allowed).any(), 'guard differs on meaningful domain'
    return dict(rows=len(a),undefined_J_rows=int(np.isnan(aj).sum()),
        representation_differences=int(differing.sum()),
        domain='guard exact except both-J-NaN and both-potential-False; ready/potential exact allbars')


def candidate(own,author,name,manifest,tickers):
    artifacts = manifest['views']['primary']['artifacts'];output = {}
    def theirs(key):return pd.read_parquet(author/artifacts[key]['path'])
    a = own_tables(own,name,'events',tickers);b = theirs('events')
    columns = [c for c in ('signal_time','parameter','eligible','cap_kind','cap','lower','target','R1','A','Tarm','base','group') if c in a and c in b]
    output['events'] = frame(a,b,['ticker','signal_bar'],columns)
    a = own_tables(own,name,'states',tickers);b = theirs('states')
    columns = ['potential','guard','ready']+[c for c in ('pi','n','sign','price','D','M','z','di','gi','B','cell','fit_valid') if c in a and c in b]
    if name=='S6-1':
        output['undefined_hour_guard'] = hourly_guard_domain(a,b)
        columns = [c for c in columns if c not in ('B','guard')]
        columns += [c for c in ('T','npos') if c in a and c in b]
    else:columns += [c for c in ('W','T','npos') if c in a and c in b]
    output['states'] = frame(a,b,['ticker','bar'],columns)
    if name=='S6-1':
        aa,bb = a[np.isfinite(a.J)].copy(),b[np.isfinite(b.J)].copy()
        output['defined_hour_J'] = frame(aa,bb,['ticker','bar'],['J','W','B','F'])
    if name=='S5-3':
        output.update(paper(own,author,name,manifest,tickers))
    for key in ('decisions','stops'):
        a = own_tables(own,name,key,tickers);b = theirs(key)
        keys = ['ticker','bar']
        columns = [c for c in ('action','signal_bar','occupied','eligible','k','b','Q','n','fit_time') if c in a and c in b]
        output[key] = frame(a,b,keys,columns)
    return output


def paper(own,author,name,manifest,tickers):
    artifacts = manifest['views']['primary']['artifacts'];output = {}
    specifications = {
        'fits':(['ticker','day','k','b'],['fit_time','Q','V','n','valid']),
        'selected_labels':(['ticker','day','selected_rank'],['episode_id','label_end','fit_time']),
        'paper_labels':(['ticker','episode_id'],['signal_time','entry_time','label_end','cap','R1','S1','A','namespace','prices']),
        'paper_transitions':(['ticker','episode_id','k'],['b','g','next_b','terminal','from_fill','to_fill','fill_time','label_end','namespace']),
        'paper_nodes':(['ticker','episode_id','k'],['b','fill','signal_bar','label_end','namespace'])}
    for key,(keys,columns) in specifications.items():
        a = own_tables(own,name,key,tickers);b = pd.read_parquet(author/artifacts[key]['path'])
        if key=='selected_labels':a = a.rename(columns={'rank':'selected_rank'})
        if key=='paper_labels' and len(a):
            ap = a.sort_values(keys).prices;bp = b.sort_values(keys).prices
            for x,y in zip(ap,bp):assert np.allclose(json.loads(x),json.loads(y),rtol=0,atol=1e-10,equal_nan=True)
            columns = [c for c in columns if c!='prices']
        output[key] = frame(a,b,keys,columns)
    return output


def compare(own,author):
    own_inventory = json.loads((own/'artifact_manifest.json').read_text())
    assert all(sha(own/key)==value for key,value in own_inventory.items())
    result = json.loads((own/'result.json').read_text())
    assert result['status']=='OWN_COMPLETE'
    author = author/'selected' if (author/'selected').is_dir() else author
    assert (author/'completion.json').is_file()
    author_result = json.loads((author/'result.json').read_text())
    logs = [json.loads(x) for x in (author/'lifecycle.jsonl').read_text().splitlines()]
    manifests = {x['name']:json.loads((author/x['manifest']).read_text()) for x in logs if x['status']=='SUCCESS'}
    output = dict(status='PASS',scope='saved tables only; no input/model/book rerun',candidates={},days={},primary_gates={})
    for name,item in result['callbacks'].items():
        manifest = manifests[name]
        if not name.startswith('control'):
            tickers = list(item['views']['primary']['position_sha256'])
            output['candidates'][name] = candidate(own,author,name,manifest,tickers)
            m = item['views']['primary']['metrics'];s = name[:2]
            baseline = result['callbacks']['control_'+s]['views']['normalized_cut_fullraw']['metrics']
            rules = {'sharpe>=1.5':m['sharpe_ew']>=1.5,
                'all_years>0':all(np.isfinite(v) and v>0 for v in m['years'].values()),
                'measure<=control':m['mera']<=baseline['mera'],
                'drawdown>=control':m['prosadka_pct']>=baseline['prosadka_pct'],
                'without_best5':m['without_best5']>=(.7 if s=='S5' else 1.)}
            theirs = author_result['centres'][name]['primary_screen']
            assert rules==theirs['conditions'] and all(rules.values())==theirs['passed'],name
            output['primary_gates'][name] = dict(passed=all(rules.values()),conditions=rules)
        for view in item['views']:
            a = pd.read_parquet(own/name/view/'days.parquet')
            b = pd.read_parquet(author/manifest['views'][view]['artifacts']['dni']['path'])
            output['days'][name+'/'+view] = frame(a,b,['ticker','den'],['net','vhody','oborot','komissiya','eksp'])
    output['own_inventory_sha256'] = sha(own/'artifact_manifest.json')
    output['author_completion_sha256'] = sha(author/'completion.json')
    return output


def main():
    p = argparse.ArgumentParser();p.add_argument('--own',type=Path,required=True);p.add_argument('--author-run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    result = compare(a.own,a.author_run)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    files = [x for x in a.out.iterdir() if x.is_file()]
    (a.out/'artifact_manifest.json').write_text(json.dumps({x.name:sha(x) for x in files},indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
