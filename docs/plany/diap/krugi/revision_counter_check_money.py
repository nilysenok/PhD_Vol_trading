"""Independent same-flow fee limit and canonical unavailable hindsight opening bound."""
import math
import pandas as pd
from revision_market_check_core import need,close,stamp,iso
C='i period net gross rf u fee xs limit'.split()
O='i t entry shift n at best last gain'.split()


def costs(daily):
    out=[]
    for i in range(12):
        frame=daily.loc[daily.i==i].sort_values(['d','t'])
        for period in ('R',*[str(y) for y in range(2015,2022)]):
            selected=frame if period=='R' else frame.loc[frame.d.str.startswith(period)]
            values={k:math.fsum(float(v) for v in selected[k]) for k in ('net','rf','u','fee','xs')};gross=values['net']+values['fee'];limit=None if values['u']==0 else (values['xs']+values['fee'])/values['u']
            if limit is not None:close(values['xs'],(limit-.0005)*values['u'])
            out.append(dict(i=i,period=period,gross=gross,limit=limit,**values))
    return pd.DataFrame(out,columns=C)


def best_open(frame,entry,exit,net,times=None):
    times=pd.DatetimeIndex(frame.vremya) if times is None else times;a=times.get_indexer([stamp(entry)])[0];z=times.get_indexer([stamp(exit)])[0];need(a>=0 and z>a,'Completed trade opening range')
    original_a,original_z=a,z;selected=frame.iloc[a:z+1];local_times=times[a:z+1];a,z=0,z-a
    opens=selected.open.to_numpy(float);closes=selected.close.to_numpy(float);div=selected['div'].to_numpy(float);position=selected.position.to_numpy(float)
    need(position[a]==1 and position[z]==0 and (position[a:z]==1).all(),'B3 saved campaign positions')
    value=-.0005+math.log(float(closes[a])/float(opens[a]));best=None;when=None;last=None
    for j in range(a+1,z+1):
        g=math.log(float(opens[j])/float(closes[j-1]));dv=.87*float(div[j]);v=value+(g+dv);current=v-.0005
        if best is None or current>best:best=current;when=local_times[j]
        if j==z:last=current;break
        value=v+math.log(float(closes[j])/float(opens[j]))
    close(last,net);need((int(last>0)-int(last<0))==(int(net>0)-int(net<0)),'B3 stored-net sign mismatch');need(best>=last,'Negative hindsight gain')
    return dict(n=int(z-a),at=iso(when),best=best,last=last,gain=best-last)


def openings(trades,signals,positions,on_book=None):
    sources={}
    for r in signals.itertuples():
        if r.entry is not None and not pd.isna(r.entry):
            key=(r.i,r.t,r.entry);need(key not in sources,'Repeated filled source');sources[key]=r
    rows=[]
    for i in range(12):
        p=positions[i];frames={str(t):b.sort_values('vremya').reset_index(drop=True) for t,b in p.groupby('ticker',sort=True)};indices={t:pd.DatetimeIndex(f.vremya) for t,f in frames.items()}
        for r in trades.loc[trades.i==i].sort_values(['t','entry']).itertuples():
            need((r.i,r.t,r.entry) in sources,'Trade source missing');s=sources[r.i,r.t,r.entry];need(pd.notna(s.wait) and pd.notna(s.fill),'Missing observed price shift');shift=float(s.wait)+float(s.fill)
            values=dict(n=None,at=None,best=None,last=None,gain=None)
            if r.exit is not None and not pd.isna(r.exit):values=best_open(frames[r.t],r.entry,r.exit,float(r.net),indices[r.t])
            rows.append(dict(i=int(r.i),t=r.t,entry=r.entry,shift=shift,**values))
        if on_book is not None:on_book(i)
    return pd.DataFrame(rows,columns=O)
