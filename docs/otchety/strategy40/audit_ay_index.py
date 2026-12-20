"""Audit only the same S2 development index. No trading logic or AY06 reruns."""
from audit_legs import OUTPUT, MASK, FILES, signed, market, sha256, datetime, timezone, np, os, json, Path


def diagnose(f):
    m=f.loc[f.sessiya=='osnovnaya']
    s=m.datetime.dt.normalize()
    z=m.loc[~s.duplicated(keep='last')]
    counts={}
    for k,g in [('bars',m),('last',z)]:
        h,l,c=(g[x].to_numpy(dtype=float) for x in ('high','low','close'))
        counts[k]=dict(rows=len(g),nonpositive_or_missing=int((~np.isfinite(c)|(c<=0)).sum()),
                       high=int((h<c).sum()),low=int((l>c).sum()),hl=int((l>h).sum()),
                       bad_extrema=int((~np.isfinite(h+l)|(h<=0)|(l<=0)).sum()))
    return counts


if __name__=='__main__':
    p=MASK.with_name('indeks_10m.parquet')
    with (OUTPUT/'index_01.jsonl').open('x') as out:
        def emit(event,**fields):
            print(json.dumps(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),calls=0,**fields),
                             sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',sha=FILES[p],source=sha256(Path(__file__).read_bytes()).hexdigest(),
             adapter=sha256(Path(__file__).with_name('audit_legs.py').read_bytes()).hexdigest())
        try:
            result=diagnose(market(signed(p,FILES[p]),True))
        except BaseException as e:
            emit('STOP',message=str(e)[:120])
            raise
        emit('PASS',**result)
