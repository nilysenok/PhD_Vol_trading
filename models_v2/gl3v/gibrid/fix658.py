"""K661-A. Restore decisions from the sealed development ledger only."""
import hashlib
import io
import sys
import pandas as pd
from .screen591 import ROOT,guard

DIR=ROOT/'early_658'
SHA={'ledger':'50729cf72c7c0c33eb0a07e96b0f695465c021693a4fec00fcfb23bfbb84370f',
     'groups':'246ee01173582e83a0b5d84c171e867ac5fd98d1cc1dfec3d79ee6160d448499',
     'decision':'ee44cee22f7d5656e4cbef118b656fad904131ced436955847f5b78f832e964f'}


def compare(v,channel):
    ref=['B','XP','T','P','OR','G','F']+[channel+m for m in 'EKDL']
    focal=channel+'R'
    if focal in ref or len(set(ref))!=11 or v[ref+[focal]].isna().any().any():
        raise ValueError('controls')
    return v[focal]+1.e-10<v[ref].min(axis=1)


def restored(ledger,groups):
    if len(ledger)!=1188:
        raise ValueError('ledger')
    rows=[]
    for tag,yr in [('T2019',2018),('full',2016)]:
        periods=list(map(str,pd.period_range('2015Q1',f'{yr-1}Q4',freq='Q')))
        for h in (1,5,22):
            a=ledger[ledger.branch.eq(tag)&ledger.h.eq(h)].pivot(index='block',columns='rule',values='loss')
            v=groups[groups.branch.eq(tag)&groups.h.eq(h)&groups.axis.eq('ticker')]
            names=v.pivot(index='key',columns='rule',values='dq')
            if set(a.index)!=set(periods+[str(yr)]) or a.shape[1]!=22 or names.shape!=(17,22):
                raise ValueError('keys')
            if names.isna().any().any() or a.isna().any().any():
                raise ValueError('coverage')
            for channel in 'SVA':
                win=compare(a,channel)
                count=int(((names.XP-names[channel+'R'])*17>1.e-10).sum())
                wins=int(win.loc[periods].sum())
                outer=bool(win.loc[str(yr)])
                passed=outer and 4*wins>=3*len(periods) and count>=9
                rows.append(dict(branch=tag,h=h,signal=channel,wins=wins,outer=outer,
                                 names=count,passed=passed))
    return pd.DataFrame(rows)


def run(check):
    guard(657,True,658)
    frames={}
    for name,digest in SHA.items():
        raw=(DIR/(name+'.csv')).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError('source')
        frames[name]=pd.read_csv(io.BytesIO(raw),float_precision='round_trip')
    fixed=restored(frames['ledger'],frames['groups'])
    print(fixed.compare(frames['decision']))
    packet=fixed.to_csv(index=False).encode()
    dst=DIR/'decision_A.csv'
    if check:
        if dst.read_bytes()!=packet:
            raise ValueError('replay')
    else:
        with dst.open('xb') as f:
            f.write(packet)


if __name__=='__main__':
    run('--check' in sys.argv)
