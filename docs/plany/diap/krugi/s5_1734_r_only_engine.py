"""Own closed1734 subset executor/selection/growth reducer, no native trades."""


def validate_child(op):
    known={'cel_atr','derzhat_dnej','dopusk_bumagi','filtr_obem','filtr_rynok',
        'filtr_shirina','filtr_trend','maks_barov','okno_vhoda','perenos','podtverzhdenie',
        'propusk_indeks','razmer','rezhim','rynok_sma','stop_atr','storony','strategiya','tf',
        'top_n','trend_sma','urovni','v','ves','vremya_vyhoda','vybor','vyhod_uroven',
        'ryad_signala','otbor_bumag','vhod_s','vyhod_rost'}
    if set(op)-known:
        raise ValueError('Unsupported1734 fields: '+str(sorted(set(op)-known)))
    fixed={'strategiya':'S5','rezhim':'proboj','storony':'long','tf':'M10',
        'ves':'1/17','perenos':True,'podtverzhdenie':True,'vyhod_uroven':False,'razmer':1.}
    if any(op.get(k)!=v for k,v in fixed.items()):
        raise ValueError('Unsupported1734 core contract')
    for k in ('cel_atr','dopusk_bumagi','filtr_rynok','filtr_shirina','filtr_trend','maks_barov','stop_atr','top_n','vybor'):
        if op.get(k) is not None:
            raise ValueError('Unsupported1734 active field: '+k)
    if op['derzhat_dnej'] not in (1,2) or op['urovni'] not in (['R2'],['R3']):
        raise ValueError('Unsupported1734 exit/level')
    if op.get('ryad_signala') not in (None,{'indeks':'ostalnye16','sdvig':0}):
        raise ValueError('Unsupported1734 relative-row contract')


def _minute(text):
    return int(text[:2])*60+int(text[3:])


def core_execute(b,entry_events,op,admission=None):
    import numpy as np
    import pandas as pd
    validate_child(op)
    times=pd.DatetimeIndex(b.vremya);dates=times.normalize();unique=dates.unique()
    dayno=unique.get_indexer(dates);minute=times.hour*60+times.minute
    edges=np.r_[0,np.flatnonzero(dayno[1:]!=dayno[:-1])+1,len(b)]
    groups=[np.arange(a,z) for a,z in zip(edges[:-1],edges[1:])]
    p=np.zeros(len(b));code=np.zeros(len(b),np.int8);blocked=0
    banned=b.zapret_div.to_numpy(bool) if 'zapret_div' in b else np.zeros(len(b),bool)
    candidates=np.flatnonzero(np.asarray(entry_events,bool))
    for i in candidates[candidates<len(b)-1]:
        if i<blocked or (admission is not None and not admission[i]):continue
        entry=i+1;delayed=False
        if op.get('vhod_s') and dayno[entry]==dayno[i] and minute[entry]<_minute(op['vhod_s']):
            delayed=True;cells=groups[dayno[i]]
            eligible=cells[(cells>=entry)&(minute[cells]>=_minute(op['vhod_s']))]
            entry=int(eligible[0]) if len(eligible) else int(cells[-1]+1)
        if entry>=len(b) or banned[entry]:continue
        entry_day=dayno[i] if delayed else dayno[entry]
        target=entry_day+int(op['derzhat_dnej']);exit_=len(b)
        if target<len(groups):
            cells=groups[target];late=cells[minute[cells]>=_minute(op['vremya_vyhoda'])]
            exit_=int(late[0]) if len(late) else int(cells[-1]+1)
        exit_=min(len(b),max(exit_,entry+1))
        p[entry:exit_]=1.
        if exit_<len(b):code[exit_-1]=1
        blocked=exit_
    return p,code


def growth_exit(b,core,codes,rule):
    import numpy as np
    import pandas as pd
    out=core.copy();reasons=codes.copy()
    dates=pd.DatetimeIndex(b.vremya).normalize();times=pd.DatetimeIndex(b.vremya)
    minute=times.hour*60+times.minute
    edges=np.r_[0,np.flatnonzero(dates[1:]!=dates[:-1])+1,len(b)]
    groups={dates[a]:np.arange(a,z) for a,z in zip(edges[:-1],edges[1:])}
    starts=np.flatnonzero((core!=0)&~np.r_[False,core[:-1]!=0])
    stops=np.flatnonzero((core!=0)&~np.r_[core[1:]!=0,False])
    for first,last in zip(starts,stops):
        stop=last+1
        if stop>=len(b) or codes[last]!=1 or dates[stop]==dates[first] or minute[stop]>=720:
            continue
        cells=groups[dates[stop]]
        before=cells[minute[cells]<_minute(rule['do'])]
        if not len(before):
            continue
        green=before[(minute[before]>=_minute(rule['s']))&
            (b.close.to_numpy()[before]>b.open.to_numpy()[before])]
        decision=int(green[0]) if len(green) else int(before[-1]);reason=9 if len(green) else 1
        if decision>=stop:
            missing=out[stop:decision+1]==0
            out[stop:decision+1][missing]=core[first]
        elif decision<last:
            out[decision+1:last+1]=0.
        reasons[last]=0;reasons[decision]=reason
    return out,reasons


def child(market,op,index_bars,relative=None):
    import pandas as pd
    import s5_1734_r_only_features as F
    import s5_1734_r_only_money as M
    validate_child(op);paths={};codes={};events={};core_paths={}
    for ticker,b in market['bary'].items():
        events[ticker]=F.signals(b,op,None if relative is None else relative[ticker],index_bars)
    admission=None;table=None
    if op.get('otbor_bumag') is not None:
        paper=dict(op);paper.pop('otbor_bumag')
        prior=child(market,paper,index_bars,relative)
        frames={t:M.book(market['bary'][t],p,t)['dni'].set_index('den').net for t,p in prior['positions'].items()}
        admission,table=F.past_admission(pd.DataFrame(frames),market['dni'],op['otbor_bumag'])
    for ticker,b in market['bary'].items():
        allowed=None if admission is None else admission[ticker].reindex(pd.DatetimeIndex(b.vremya).normalize()).to_numpy()
        p,k=core_execute(b,events[ticker]['entry'],op,allowed)
        core_paths[ticker]=p.copy()
        if op.get('vyhod_rost') is not None:p,k=growth_exit(b,p,k,op['vyhod_rost'])
        paths[ticker]=p;codes[ticker]=k
    return dict(positions=paths,core_positions=core_paths,codes=codes,events=events,admission=table)
