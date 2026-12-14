"""Observed phases of five immutable R books. No counterfactual pricing."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
from retro_books import HERE,RUN,BEGIN,END,input_frame,read,sha,check,match,drawdowns

IDS = ('REF118-S5','REF118-S6','S5-1','S5-2','S6-1')
TAGS = ('D','E','M','H','M++','M+-','M-+','M--')


def split_paper(b,days,deals,dd,removed):
    b = b.sort_values('vremya')
    x = b.position.to_numpy(float)
    p = np.r_[0.,x[:-1]]
    time = pd.DatetimeIndex(b.vremya)
    day = time.normalize()
    check(time.is_unique and np.isin(x,[0,1]).all() and not x[day<BEGIN].any() and day.max()<=END,'raw grid')
    op,cl = b.open.to_numpy(float),b.close.to_numpy(float)
    g = p*(np.log(op/np.r_[op[0],cl[:-1]])+.87*b['div'].to_numpy(float))
    z = g+x*np.log(cl/op)-.0005*abs(x-p)
    cash = pd.DataFrame(dict(net=z,G=g,active=(p+x)>0),index=day).groupby(level=0).agg(
        net=('net','sum'),G=('G','first'),active=('active','max'))
    base = days.set_index('den').sort_index()
    active = base.eksp>0
    check(cash.index.equals(base.index) and (cash.active==active).all(),'active dates')
    match(cash.net.to_numpy(),base.net.to_numpy(),'daily net')
    buys,sales = np.flatnonzero(x>p),np.flatnonzero(x<p)
    orders = list(deals.sort_values('vhod').itertuples())
    check(len(buys)==len(orders) and len(sales)==len(buys)-int(x[-1]),'transitions')
    used = set()
    for i,(r,h) in enumerate(zip(orders,buys)):
        start = day[h]
        open_end = i==len(sales)
        last = day[-1] if open_end else day[sales[i]]
        check(r.vhod==time[h] and (pd.isna(r.vyhod) if open_end else r.vyhod==time[sales[i]]),'trade id')
        f = base.loc[start:last].net
        match(f.sum(),r.rezultat,'full trade')
        for d,v in f.items():
            check(d not in used and active.at[d],'overlap')
            used.add(d)
            tag = 'E' if d==start else 'H'
            if d==last and not open_end:
                tag = 'D' if d==start else 'M'
            gap = float(cash.at[d,'G'])
            inside = dd['start']<str(d.date())<=dd['end']
            yield dict(part='R1' if start.year<=2018 else 'R2',tag=tag,
                first='+' if f.iloc[0]>0 else '-',net=v,g=gap,t=v-gap,
                removed=r.trade_id in removed,wins=float(v>0)/int(active.sum()),inside=inside)
    check(used==set(base.index[active]),'all active dates')


def summarize(rows):
    frame = pd.DataFrame(rows)
    out = {}
    for part in ('R1','R2'):
        for tag in TAGS:
            mask = (frame.part==part)&(frame.tag==tag[0])
            if len(tag)>1:
                mask &= (frame['first']==tag[1])&((frame.g>0)==(tag[2]=='+'))
            a = frame[mask]
            def sums(b):
                return [float(b[k].sum()) for k in ('net','g','t')]
            out[part+'/'+tag] = [len(a),int((a.net>0).sum()),int(((a.g>0)&(a.net<=0)).sum()),
                int(((a.g<=0)&(a.net>0)).sum()),int(a.removed.sum()),*sums(a),*sums(a[~a.removed]),
                float(a.wins.sum()),*sums(a[a.inside])]
        match(np.sum([out[part+'/'+tag] for tag in TAGS[4:]],axis=0),out[part+'/M'],'M partition')
    return out


def describe(t,m):
    trades,tops = t['trades'],t['best5_selected']
    chosen = set(tops.trade_id)
    ranking = trades.sort_values(['rezultat','vhod','ticker'],ascending=[False,True,True],kind='stable')
    check(trades.trade_id.is_unique and len(chosen)==len(tops)==m['removed_best5']
          and chosen==set(ranking.trade_id.iloc[:len(tops)]),'best five')
    days = t['dni']
    dd = drawdowns(days[days.den.between(BEGIN,END)].pivot(index='den',columns='ticker',values='net')
                   .sort_index().fillna(0.))
    check(len(dd)==17 and set(t['positions'].ticker)==set(dd),'universe')
    records = []
    for k,b in t['positions'].groupby('ticker'):
        records.extend(split_paper(b,days[days.ticker==k],trades[trades.ticker==k],dd[k],chosen))
    out = summarize(records)
    totals = np.sum([v for k,v in out.items() if len(k)==4],axis=0)
    check(totals[0]==m['dnej_v_pozicii'],'active total')
    match(totals[11]*100/17,m['dolya_pribylnyh_dnej_pct'],'win share')
    match(totals[12]*100/17,m['prosadka_pct'],'drawdown')
    match(totals[5],trades.rezultat.sum(),'net')
    match(totals[8],trades.rezultat.sum()-tops.rezultat.sum(),'K')
    return out


def load():
    root = RUN/'diap_c128_author_01/selected'
    evidence = HERE/'c128_evidence.json'
    bindings = read(evidence)
    hashes = {p.name:sha(p) for p in (evidence,HERE/'retro_books.py',HERE.parent/'kartochki/C129_CLOCK.md',
                                      HERE.parent/'zadaniya/C129_CLOCK.md')}
    def bound(path):
        actual = sha(path)
        key = str(path.relative_to(HERE.parents[3]))
        check(bindings['sha256'][key]==actual,'C128 binding')
        hashes[key] = actual
        return path
    groups = {}
    for event in map(json.loads,bound(root/'lifecycle.jsonl').read_text().splitlines()):
        k = event.get('name','').removeprefix('C128:')
        if event['status']!='SUCCESS' or k not in IDS:
            continue
        p = bound(root/event['manifest'])
        check(sha(p)==event['manifest_sha256'] and read(p)['name']=='C128:'+k,'identity')
        v = read(p)['views']['primary']
        t = {}
        for label in ('positions','dni','trades','best5_selected'):
            obj = v['artifacts'][label]
            hashes[obj['path']] = obj['sha256']
            t[label] = input_frame(root,obj)
        for tag,values in describe(t,v['metrics']).items():
            check(k+'/'+tag not in groups,'duplicate')
            groups[k+'/'+tag] = values
    check(len(groups)==80,'inventory')
    return dict(groups=groups,hashes=hashes)


def publish(dest,source):
    with dest.with_suffix('.jsonl').open('x') as out:
        def emit(status,**details):
            print(json.dumps(dict(status=status,**details)),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',code=sha(Path(__file__)))
        try:
            values = source()
            with dest.open('x') as stream:
                json.dump(values,stream,indent=2,allow_nan=False)
            emit('SUCCESS',sha256=sha(dest))
        except BaseException as exc:
            emit('ERROR',detail=str(exc))
            raise


if __name__=='__main__':
    publish(HERE.parent/'state/clock129_author.json',load)
