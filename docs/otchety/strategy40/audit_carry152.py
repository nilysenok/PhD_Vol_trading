"""Attribute settled cash by date vs BI03. No new signals, parameters, or orders."""
from audit_reversal import (HERE,DATA,BytesIO,np,json,datetime,timezone,os,registry,trace,
                            ledger,signed,sha256,Path,require,re,sys)


def audit(log):
    rows = {n:(row,journal,folder) for n,row,journal,folder in registry(152)}
    folder,pins = trace(*rows[152])
    source, = [j for j in rows[98][1] if j['id']=='calendar02a' and j['state']=='COMPLETE']
    ref = source['output']['reference.npz']
    log('INPUT',reference=ref,trades={k:v for k,v in pins.items() if k.endswith('.npz')})
    with np.load(BytesIO(signed(DATA/'calendar02a/reference.npz',ref))) as f:
        days = f['days'].astype('datetime64[D]')
        base = f['net']
        used = (f['exp']>0)|(base!=0)
    with np.load(BytesIO(signed(folder/'signals.npz',pins['signals.npz']))) as f:
        require(np.array_equal(f['days'].astype('datetime64[D]'),days) and len(days)==1709 and
                str(days[-1])=='2021-12-30' and np.all(days[1:]>days[:-1]),'scope')
    earlier = days<np.datetime64('2019-01-01')
    for mode in ('base','b7','late','joint'):
        fname = mode+'.npz'
        with np.load(BytesIO(signed(folder/fname,pins[fname]))) as f:
            net,active = ledger(f['C'],len(days))
        y = net.sum(axis=1)
        own = active.any(axis=1)
        best = np.argsort(-y,kind='stable')[:3]
        if mode=='base':
            fixed = best.copy()
        data = {}
        for half,keep in [('R1',earlier),('R2',~earlier)]:
            bins = {}
            for label,mask in [('both',used&own),('only_C',own&~used),('only_BI03',used&~own),
                               ('neither',~used&~own)]:
                w = keep&mask
                bins[label] = dict(days=int(w.sum()),cents=int(y[w].sum()),bi03_rub=float(base[w].sum()))
            require(sum(v['days'] for v in bins.values())==keep.sum() and
                    sum(v['cents'] for v in bins.values())==y[keep].sum() and
                    abs(sum(v['bi03_rub'] for v in bins.values())-base[keep].sum())<1.e-6,'split')
            data[half] = bins
        log('RESULT',scenario=mode,split=data,net=int(y.sum()),best=[str(days[t]) for t in best],
            without_scenario_three=int(y.sum()-y[best].sum()),without_base_three=int(y.sum()-y[fixed].sum()),
            without_best_stock=int(y.sum()-net.sum(axis=0).max()),
            without_both=int(np.delete(net,best,axis=0).sum()-np.delete(net,best,axis=0).sum(axis=0).max()))


if __name__=='__main__':
    target, = sys.argv[1:]
    require(re.fullmatch(r'carry152_[0-9]{2}\.jsonl',target),'target')
    with (HERE/target).open('x') as out:
        def emit(event,**fields):
            entry = dict(event=event,utc=datetime.now(timezone.utc).isoformat(),calls=0,**fields)
            print(json.dumps(entry,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',code={p.name:sha256(p.read_bytes()).hexdigest() for p in
                           (Path(__file__),HERE/'audit_reversal.py')})
        try:
            audit(emit)
        except Exception as exc:
            emit('ERROR',reason=str(exc)[:240])
            raise
        emit('PASS')
