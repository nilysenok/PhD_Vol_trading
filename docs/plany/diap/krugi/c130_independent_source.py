"""Independent pivot and direction/peer distributions; source decisions ignore book state."""
import json,math
import pandas as pd
from c114_independent_source import EVENT
from c130_independent_data import window,above,day_rows
AUDIT=['ticker','bar','kind','detail']


def hexes(values):return [None if v is None else float(v).hex() for v in values]


def encode(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def known(at,error):return error is None or (at<=error[0] if error[1] else at<error[0])


def event(t,z,d,w,minute,name,offset,feature,kind):
    at=d+pd.Timedelta(minutes=minute);start=at-pd.Timedelta(minutes=10)
    return dict(ticker=t,source_id=f'C130|{t}|{at.isoformat()}|{name}|{offset}',strategy='S5' if kind=='pivot' else 'S6',bar=int(z['cols']['bar'][w['i']]),
        signal_start=start,signal_time=at,signal_date=d,admission_ready=True,Q0=float(z['q0'][d]),L_star=feature,reason=kind)


def pivots(data,name,offset,error):
    audit=[];events=[];minute=1070+10*offset;mode=name[5:-3] if name.endswith('S5') else 'CENTRE'
    for t,z in sorted(data.items()):
        for old,d in zip(z['dates'],z['dates'][1:]):
            at=d+pd.Timedelta(minutes=minute)
            if not known(at,error):continue
            w=window(z,d,minute);before=window(z,old,minute,False)
            if w is None or before is None:continue
            p=z['full'][old];prev=float(z['cols']['close'][z['spans'][old][-1]]);a,b=above(z,before,p),above(z,w,p)
            common=prev<=p and w['c']>p and a[0]>0 and b[0]>0
            price=common and b[1]>a[1];size=common and b[0]>a[0]
            yes=bool(common if mode=='HOME' else price if mode=='PRICE' else size if mode=='SIZE' else price and b[2]>a[2] if mode=='TOTAL' else price and size)
            audit.append(dict(ticker=t,bar=int(z['cols']['bar'][w['i']]),kind='pivot',detail=encode(dict(p=p.hex(),prev=prev.hex(),c=w['c'].hex(),old=hexes(a),new=hexes(b),yes=yes))))
            if yes:events.append(event(t,z,d,w,minute,name,offset,p,'pivot'))
    return pd.DataFrame(audit,columns=AUDIT),pd.DataFrame(events,columns=EVENT)


def daytime(data,name,offset,error,prepared=None):
    audit=[];events=[];minute=780+10*offset;rows=day_rows(data,minute) if prepared is None else prepared
    mode=name[5:-3] if name.endswith('S6') else 'NEGATIVE' if name.endswith('-1') else 'SHARE'
    for d,available in sorted(rows.items()):
        if not known(d+pd.Timedelta(minutes=minute),error):continue
        for t,w in sorted(available.items()):
            peers=[[other,float(v['share']),bool(v['c']>v['w'])] for other,v in sorted(available.items()) if other!=t]
            up,down=w['up'],w['down'];base=up[0]>0 and down[0]>0 and w['c']>w['w'];order=base and up[2]>down[2]
            if mode=='UP':yes=base
            elif mode=='ORDER':yes=order
            elif mode=='BIG':yes=order and up[1]>down[1]
            elif mode=='COUNT':yes=order and up[0]<down[0]
            elif mode=='NEGATIVE':yes=order and up[1]<down[1]
            else:
                base=w['c']<w['w'] and len(peers)>(len(data)-1)/2
                yes=base if mode=='DISCOUNT' else base and sum(v[2] for v in peers)>len(peers)/2 if mode=='MAJ' else base and math.fsum(v[1] for v in peers)/len(peers)>.5
            detail=dict(w=w['w'].hex(),c=w['c'].hex(),up=[up[0],*hexes(up[1:])],down=[down[0],*hexes(down[1:])],peers=[[a,b.hex(),c] for a,b,c in peers],yes=bool(yes))
            audit.append(dict(ticker=t,bar=int(data[t]['cols']['bar'][w['i']]),kind='day',detail=encode(detail)))
            if yes:events.append(event(t,data[t],d,w,minute,name,offset,w['w'],'day'))
    return pd.DataFrame(audit,columns=AUDIT),pd.DataFrame(events,columns=EVENT)
