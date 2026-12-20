import numpy as np
from test_95 import sample
from gated import measured


def test_forecast_weight():
    f,g = sample()
    g['k'] = g['c']>100
    g['month'] = np.arange(len(g['k']))//189
    g['o'][315:324,0] = np.nan
    a,b = measured(105,f,g)
    g['c'][567:] *= 2
    q,r = measured(105,f,g)
    for source,later in [(a,q),(b,r)]:
        for k,x in source.items():
            np.testing.assert_array_equal(x[:567],later[k][:567])
    for key in 'AB':
        assert np.any(abs(a[key]-a['U'])>1e-4)
    t = np.arange(len(g['k']))//9%21
    assert (b['C'][t!=0]==b['C2'][t!=0]).all()
