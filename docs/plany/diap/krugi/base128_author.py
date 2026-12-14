"""Only closed R archive. Attribute the original full-book removal to cohorts."""
from pathlib import Path
import json
import os
import pandas as pd
from retro_books import HERE, RUN, BEGIN, END, input_frame, read, sha, check, match

STATE = HERE.parent/'state'


def classify(s,frame,selected,n):
    t = frame.copy()
    t['day'] = pd.to_datetime(t.vhod).dt.normalize()
    t['exit'] = pd.to_datetime(t.vyhod).dt.normalize()
    t = t[t.day.between(BEGIN,END)].sort_values(['ticker','vhod']).copy()
    check(t.trade_id.is_unique and selected.is_unique and len(selected)==n
          and selected.isin(t.trade_id).all(),'removed IDs')
    check(t.rezultat.notna().all() and (t.exit.isna()|t.exit.between(t.day,END)).all(),'values')
    t['top'] = t.trade_id.isin(selected)
    masks = {'all':t.day.notna()}
    if s=='S5':
        grouped = t.groupby('ticker')
        first = grouped.cumcount()==0
        check((first|(grouped.exit.shift()<t.day)).all(),'same-day reuse')
        prev = grouped.rezultat.shift()
        multi = t.groupby('day').ticker.transform('nunique')>=2
        masks.update(loss=prev<0,nonloss=prev>=0,first=first,multi=multi,single=~multi)
    else:
        masks.update(day=t.day==t.exit,other=t.day!=t.exit)
    out = {}
    for part,subset in [('R1',t.day.dt.year<=2018),('R2',t.day.dt.year>=2019)]:
        for label,flag in masks.items():
            r = t.loc[subset&flag]
            out[f'{s}/{label}/{part}'] = [len(r),r.day.nunique(),r.ticker.nunique(),
                int(r.top.sum()),float(r.rezultat.sum()),float(r.loc[~r.top,'rezultat'].sum())]
        for labels in ([['first','loss','nonloss'],['single','multi']] if s=='S5' else [['day','other']]):
            for i in [0,3,4,5]:
                match(sum(out[f'{s}/{k}/{part}'][i] for k in labels),out[f'{s}/all/{part}'][i],'partition')
    return out


def load():
    root = RUN/'diap_c126_author_01/selected'
    evidence = HERE/'c126_evidence.json'
    bindings = read(evidence)
    hashes = {str(p.name):sha(p) for p in (evidence,HERE/'retro_books.py',HERE.parent/'kartochki/C128_BASE.md')}
    def bound(path):
        actual = sha(path)
        key = str(path.relative_to(HERE.parents[3]))
        check(bindings['sha256'][key]==actual,'C126 binding')
        hashes[key] = actual
        return path
    rows = (bound(root/'lifecycle.jsonl')).read_text().splitlines()
    result = {}
    for event in map(json.loads,rows):
        if event['status']=='SUCCESS' and event['name'] in ('C126:REF118-S5','C126:CTRL-S6'):
            s = event['strategy']
            manifest = bound(root/event['manifest'])
            check(event['manifest_sha256']==sha(manifest),'digest')
            record = read(manifest)
            check(record['name']==event['name'] and s not in result,'identity')
            v = record['views']['primary' if s=='S5' else 'normalized_cut_fullraw']
            def get(k,cols):
                rec = v['artifacts'][k]
                hashes[rec['path']] = rec['sha256']
                return input_frame(root,rec,cols)
            t = get('trades',['ticker','trade_id','vhod','vyhod','rezultat'])
            selected = get('best5_selected',['trade_id']).trade_id
            result[s] = classify(s,t,selected,v['metrics']['removed_best5'])
    check(result.keys()=={'S5','S6'},'coverage')
    return dict(groups=result['S5']|result['S6'],hashes=hashes)


if __name__=='__main__':
    dest = STATE/'base128_author.json'
    with dest.with_suffix('.jsonl').open('x') as out:
        def emit(status,**details):
            print(json.dumps(dict(status=status,**details)),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',code=sha(Path(__file__)))
        try:
            values = load()
            with dest.open('x') as stream:
                json.dump(values,stream,indent=2,allow_nan=False)
            emit('SUCCESS',sha256=sha(dest))
        except BaseException as exc:
            emit('ERROR',detail=str(exc))
            raise
