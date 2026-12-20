"""One diagnostic of the two published synthetic score frames, without trading callbacks."""
import hashlib
import io
import json
import os
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent
S5=HERE.parent
TEMP=S5.parents[3]/'data/run/strategy40/S5'
MODE='study503_matrix_01'
SHA='63bc084eadbfb05855a12ed38e49e15f2102de5fead86453e7299c106fa250dd'
AXES=['sh','annual','dd','days']


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path,pin):
    assert path.resolve(strict=True)==path and path.stat().st_nlink==1
    raw=path.read_bytes()
    assert digest(raw)==pin
    return raw


def run():
    assert __debug__
    log=HERE/'front01.jsonl'
    with log.open('x') as out:
        def mark(status,**data):
            print(json.dumps(dict(event=status,calls=0,**data),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        mark('START',sha=SHA,source=digest(Path(__file__).read_bytes()))
        try:
            path=S5/'study03'/(MODE+'.jsonl')
            events=list(map(json.loads,read(path,SHA).splitlines()))
            assert events[0]['mode']=='matrix' and events[-1]['reason']=="ValueError('delta scores dominated 1.0')"
            pins={q['role']:q['files']['scores']['sha256'] for q in events if q['event']=='PUBLISHED'}
            tables=[]
            assert list(pins)==['author','independent']
            for name,pin in pins.items():
                raw=read(TEMP/MODE/name/'scores.parquet',pin)
                frame=pd.read_parquet(io.BytesIO(raw)).set_index('book')
                assert len(frame)==24 and frame.index.is_unique
                for a,row in frame.iloc[1:].iterrows():
                    choices=frame[frame.family==row.family]
                    exact=[k for k,q in choices.iterrows() if
                           all(q[f]>=row[f] for f in AXES) and any(q[f]>row[f] for f in AXES)]
                    assert ','.join(exact)==row.superior and len(exact)==row.dominated
                tables.append(frame)
            x,y=tables
            assert x.index.equals(y.index)
            diff=(x[AXES]-y[AXES]).abs().max()
            assert max(diff)<=2e-12
            pairs=[]
            for a,r in x.iloc[1:].iterrows():
                for b in sorted(set(r.superior.split(','))^set(y.at[a,'superior'].split(','))):
                    if b:
                        pairs.append(dict(target=a,other=b,
                            values=[{k:[float(z.at[a,k]),float(z.at[b,k])] for k in AXES} for z in tables]))
            assert pairs
            assert read(path,SHA)
            print(pairs)
            mark('SUCCESS',pins=pins,maximum=diff.to_dict(),pairs=pairs)
        except BaseException as e:
            mark('ERROR',reason=repr(e))
            raise
    print(digest(log.read_bytes()))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    run()
