"""Single native portfolio pass with honest observability; stdlib-only import."""
import copy
import time

from s5_1734_r_artifacts import digest


def transitions(bars,positions,trades):
    import numpy as np
    import pandas as pd
    frames = []
    for ticker,position in positions.items():
        previous = np.r_[0.,position[:-1]]
        changed = np.flatnonzero(position!=previous)
        reasons = {pd.Timestamp(row.vyhod):row.prichina for row in
            trades[trades.ticker==ticker].itertuples() if pd.notna(row.vyhod)}
        for i in changed:
            timestamp = pd.Timestamp(bars[ticker].vremya.iloc[i])
            frames.append(dict(ticker=ticker,vremya=timestamp,old_position=float(previous[i]),
                position=float(position[i]),delta=float(position[i]-previous[i]),
                reason=reasons.get(timestamp,'entry' if previous[i]==0 else 'position_change')))
    return pd.DataFrame(frames,columns=['ticker','vremya','old_position','position','delta','reason'])


def collect(market,description,native):
    import numpy as np
    import pandas as pd
    started = time.perf_counter()
    op = native.V.normalizovat(copy.deepcopy(description))
    if op['razmer']!=.74 or len(op.get('portfel',[]))!=20 or op['strategiya']!='S5':
        raise ValueError('Frozen S5 size0.74/K20 contract changed')
    children = []
    def collector(rynok,child):
        value = native.E._odin(rynok,child)
        positions,trades,table = value
        children.append(dict(hash=native.V.hash_opisaniya(child),opisanie=copy.deepcopy(child),
            positions={t:p.copy() for t,p in positions.items()},sdelki=trades.copy(),
            otbor_bumag=None if table is None else table.copy(),
            executed_transitions=transitions(rynok['bary'],positions,trades)))
        return value
    positions,trades,service = native.CP.schitat(market,op,collector)
    if len(children)!=20:
        raise ValueError('Single-pass collector did not observe20 child paths')
    native.E._plecho(market,positions)
    parts = []
    for ticker in market['bumagi']:
        frame = native.I.v_dni(market['bary'][ticker],positions[ticker]).copy()
        frame.insert(0,'ticker',ticker)
        parts.append(frame)
    days = pd.concat(parts,ignore_index=True)[native.E.KOLONKI_DNEJ].sort_values(
        ['ticker','den'],kind='stable').reset_index(drop=True)
    trades = trades.sort_values(['vhod','ticker'],kind='stable').reset_index(drop=True) if len(trades) else native.E._pustye_sdelki()
    residual = float(trades.rezultat.sum()-days.net.sum()+service['vzaimozachet'])
    if not abs(residual)<1e-10:
        raise ValueError(f'Native weighted-child/netting reconciliation failed:{residual}')
    vyn = service.pop('vynuzhdennyh_perenosov')
    service = dict(vynuzhdennyh_perenosov=vyn,sekund=time.perf_counter()-started,**service)
    events = pd.concat([pd.DataFrame(dict(ticker=t,vremya=market['bary'][t].vremya,poz=p))
        for t,p in positions.items()],ignore_index=True)
    return dict(hash=native.V.hash_opisaniya(op),strategiya='S5',klyuch_rynka=market['klyuch'],
        sluzhebnoe=service,dni=days,sdelki=trades,pozicii=events,positions=positions,
        children=children,executed_transitions=transitions(market['bary'],positions,trades),
        raw_potential_sob=None,raw_sob_status='unavailable_public_API',
        child_reconciliation_residual=residual,position_sha256=digest(positions))


def metrics(market,result,native):
    import pandas as pd
    out = {}
    for name in ('R','R1','R2'):
        out[name] = native.P.pokazateli(result['dni'],market['stavka'],native.D.OKNA[name],market['bumagi'])
    out['R_mera'] = native.P.mera('S5',out['R'])
    series = native.P.ryad_portfelya(result['dni'],market['stavka'],native.D.OKNA['R'],market['bumagi'])
    out['years'] = {str(y):native.P.srez_goda(series,pd.Timestamp(y,1,1),pd.Timestamp(y,12,31))
        for y in range(2015,2022)}
    reduced,count = native.ST.bez_luchshih_sdelok(result['dni'],result['sdelki'],native.D.OKNA['R'],.05)
    out['without_best5'] = native.P.pokazateli(reduced,market['stavka'],native.D.OKNA['R'],market['bumagi'])
    out['removed_best5'] = int(count)
    out['right_mark'] = {t:dict(timestamp=str(market['bary'][t].vremya.iloc[-1]),
        close=float(market['bary'][t].close.iloc[-1]),position=float(p[-1])) for t,p in result['positions'].items()}
    out['position_sha256'] = result['position_sha256']
    return out


def irao_carry(market,result):
    import numpy as np
    import pandas as pd
    if 'IRAO' not in market['bary']:
        return dict(status='IRAO unavailable in fixture')
    b = market['bary']['IRAO']
    old = np.flatnonzero(b.vremya.to_numpy()<np.datetime64('2015-01-01'))
    new = np.flatnonzero(b.vremya.to_numpy()>=np.datetime64('2015-01-01'))
    if not len(old) or not len(new):
        return dict(status='boundary unavailable; no no-carry claim')
    i,j = int(old[-1]),int(new[0])
    gap = float(np.log(b.open.iloc[j]/b.close.iloc[j-1]))
    rows = []
    paths = [('aggregate',result['positions']['IRAO'],1.)]
    paths += [(c['hash'],c['positions']['IRAO'],.74/20) for c in result['children']]
    for name,p,weight in paths:
        rows.append(dict(path=name,old_position=float(p[i]),new_position=float(p[j]),
            prev_position_at_gap=float(p[j-1]),weight=weight,gap_log=gap,
            raw_gap_contribution=float(p[j-1]*gap*weight),
            fee=float(.0005*abs(p[j]-p[j-1])*weight),
            dividend=float(p[j-1]*.87*b.get('div',pd.Series(0.,index=b.index)).iloc[j]*weight),
            inherited_series=bool(p[i]!=0 and np.all(p[i:j]!=0))))
    return dict(status='RAW diagnostic only',old_timestamp=str(b.vremya.iloc[i]),
        new_timestamp=str(b.vremya.iloc[j]),old_close=float(b.close.iloc[i]),
        new_open=float(b.open.iloc[j]),paths=pd.DataFrame(rows),
        units='native per-paper net; divide17 for portfolio contribution')


def feature_trace(market,descriptors,native):
    """Partial pure SR observables, never full strategy Sob or another money run."""
    import numpy as np
    import pandas as pd
    irao = market['bary'].get('IRAO')
    if irao is None:
        return dict(status='IRAO unavailable in fixture',raw_sob_status='unavailable_public_API')
    before = irao[irao.vremya<pd.Timestamp('2015-01-01')]
    after = irao[irao.vremya>=pd.Timestamp('2015-01-01')]
    if before.empty or after.empty:
        return dict(status='boundary unavailable',raw_sob_status='unavailable_public_API')
    times = (before.vremya.iloc[-1],after.vremya.iloc[0])
    settings,members = {},[]
    for descriptor in descriptors:
        for child in native.CP.uchastniki(descriptor['opisanie']):
            if child.get('ryad_signala') is not None:
                key = (child['ryad_signala']['sdvig'],tuple(child['urovni']))
                settings[key] = child
                members.append(dict(descriptor=descriptor['id'],child_hash=native.V.hash_opisaniya(child),setting=str(key)))
    observations = []
    rm = native.SR._izmeneniya(market)
    boundary = []
    irao_number = list(market['bumagi']).index('IRAO')
    for timestamp in times:
        grid = int(market['setka'].searchsorted(timestamp))
        for k,ticker in enumerate(market['bumagi']):
            other = np.delete(rm[grid],k)
            count = int(np.isfinite(other).sum())
            boundary.append(dict(timestamp=str(timestamp),ticker=ticker,
                irao_rm=float(rm[grid,irao_number]),other_observed=count,
                other_mean=float(np.nanmean(other)) if count else 0.))
    for (shift,levels),child in settings.items():
        series = native.SR.ryady(market,shift)
        for ticker,b in market['bary'].items():
            x = series[ticker]
            matrix = native.SR.urovni_ryada(b,x)
            raw,strength,level = native.SR.sobytiya(b,child,x,native.SG.IUR)
            indices = set()
            for time_ in times:
                k = int(b.vremya.searchsorted(time_))
                indices |= {i for i in (k-1,k,k+1) if 0<=i<len(b)}
            for i in sorted(indices):
                observations.append(dict(setting=str((shift,levels)),ticker=ticker,
                    timestamp=b.vremya.iloc[i],x=float(x[i]),index=float(np.log(b.close.iloc[i])-x[i]),
                    levels=matrix[i].tolist(),relative_event=int(raw[i]),strength=float(strength[i]),level=int(level[i])))
    return dict(namespace='pure_unfiltered_relative_features_not_full_Sob',
        raw_potential_sob=None,raw_sob_status='unavailable_public_API',
        selected_market_sha256=digest(market),settings=len(settings),members=members,
        observations=observations,boundary_index=boundary,money_reruns=0)
