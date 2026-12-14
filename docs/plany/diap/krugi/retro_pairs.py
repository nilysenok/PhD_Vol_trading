"""Descriptive overlap using published entries and W5 identity."""
import argparse
import json
from pathlib import Path
from retro_books import HERE, BEGIN, END, indexed, input_frame, check, sha, match, drawdowns

STATE = HERE.parent/'state'


def extract(root,view,side,hashes):
    data = {}
    for key in ('trades','best5_selected','dni'):
        source = view['artifacts'][key]
        hashes[side+'_'+key] = source['sha256']
        data[key] = input_frame(root,source)
    t = data['trades']
    selected = data['best5_selected']
    t = t.loc[t.vhod.dt.normalize().between(BEGIN,END)].copy()
    check(t.trade_id.is_unique and selected.trade_id.is_unique and
          set(selected.trade_id)<=set(t.trade_id),'W5 trade IDs')
    t['rest'] = t.rezultat.mask(t.trade_id.isin(selected.trade_id),0.)
    match(t.rest.sum(),t.rezultat.sum()-selected.rezultat.sum(),'removed')
    t['date'] = t.vhod.dt.normalize()
    summary = t.groupby(['ticker','date']).agg(
        first=('vhod','min'),net=('rezultat','sum'),rest=('rest','sum'))
    d = data['dni']
    net = d.loc[d.den.between(BEGIN,END)].pivot(index='den',columns='ticker',values='net').sort_index().fillna(0.)
    check(net.shape[1]==17,'ticker count')
    match(net.sum().sum(),summary.net.sum(),'financial identity')
    total = net.sum(axis=1).clip(upper=0.)
    dd = drawdowns(net)
    loss = dict(loss=float(total.sum()),sync_loss=float(total[(net<0).sum(axis=1)>=3].sum()),
        dd=sum(r['dd'] for r in dd.values()),sync_dd=sum(r['sync'] for r in dd.values()))
    match(loss['dd']*100/17,view['metrics']['prosadka_pct'],'mean DD')
    return summary.add_prefix(side+'_'),loss,t


def compare(a,b):
    joint = a.join(b,how='outer')
    u,v = joint.a_first,joint.b_first
    groups = {}
    for k,index in [('common',u.notna()&v.notna()),('candidate',v.isna()),('control',u.isna()),
                    ('earlier',u<v),('same',u==v),('later',u>v)]:
        sub = joint[index]
        groups[k] = dict(n=len(sub),a=float(sub.a_net.sum()),b=float(sub.b_net.sum()),
            a_rest=float(sub.a_rest.sum()),b_rest=float(sub.b_rest.sum()))
    for key in groups['common']:
        match(groups['common'][key],sum(groups[k][key] for k in ('earlier','same','later')),key)
    return groups


def run(folder):
    folder.mkdir(exist_ok=False)
    hashes,report = {},{}
    with (folder/'journal.jsonl').open('x') as log:
        print(json.dumps(dict(status='START',files={p.name:sha(p) for p in (
            Path(__file__),HERE/'retro_books.py',HERE.parent/'kartochki/RETRO_R_PAIRS.md')})),file=log,flush=True)
        for n,ids in [(117,[3]),(118,[1]),(121,[1,2,3])]:
            root,views = indexed(n)
            for s in ('S5','S6'):
                ref = views['B0-'+s]['primary'] if n==121 else views['control_'+s]['normalized_cut_fullraw']
                for i in ids:
                    label = f'{s}-{i}'
                    key = f'C{n}:'+label
                    hashes[key] = {}
                    print(json.dumps(dict(status='READ',key=key)),file=log,flush=True)
                    a,ad,_ = extract(root,views[label]['primary'],'a',hashes[key])
                    b,bd,t = extract(root,ref,'b',hashes[key])
                    report[key] = dict(groups=compare(a,b),a=ad,b=bd,
                        early=float(t.rezultat[t.vhod.dt.hour<18].sum()),
                        late=float(t.rezultat[t.vhod.dt.hour>=18].sum()))
                    print(json.dumps(dict(status='OK',key=key,inputs=hashes[key])),file=log,flush=True)
        path = folder/'result.json'
        with path.open('x') as f:
            json.dump(report,f,sort_keys=True,allow_nan=False)
        print(json.dumps(dict(status='END',sha256=sha(path))),file=log)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args().out)
