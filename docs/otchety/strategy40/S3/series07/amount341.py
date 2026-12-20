"""Two completed days only. Compare exact Boolean restrictions before positions."""
import numpy as np


def measure(d,base,v,raw,tickers):
    import rules341,peer341
    assert len(tickers)==17 and tickers.count('VTBR')==1
    assert v.shape==d['hour_c'].shape==raw.shape
    scale=np.array([5000 if s=='VTBR' else 1 for s in tickers])
    np.testing.assert_array_equal(v,np.where(raw>0,raw/scale,np.nan))
    independent=np.where(raw>0,raw*np.array([1 if s=='VTBR' else 2.**(k+1)
                                            for k,s in enumerate(tickers)]),np.nan)
    output=rules341.compute(d,v)
    other=peer341.compute(d,independent)
    check=rules341.compute(d,independent)
    for k in ('ok',*rules341.LIVE):
        np.testing.assert_array_equal(output[k],check[k],err_msg='unit '+k)
        np.testing.assert_array_equal(output[k],other[k],err_msg='review '+k)
        assert not (output[k]&~output['ok']).any()
        output[k].setflags(write=False)
        other[k].setflags(write=False)
    features={'rule_'+k:x for k,x in output.items()}
    features.update({'peer_'+k:x for k,x in other.items()})
    rights=np.zeros_like(base)
    rights[1:]=base[1:]&d['row'][1:,None]&d['k'][:-1]
    eligible=rights&output['ok']
    assert eligible.sum()>=.9*rights.sum()>0,'coverage below 90%'
    coverage=dict(rights=rights.sum(0).tolist(),ok=eligible.sum(0).tolist(),
        eligible=int(eligible.sum()),full=output['ok'][d['row']].sum(0).tolist(),scale=True,
        eligible_date=int(eligible.any(1).sum()),ticker=list(tickers))
    return features,coverage
