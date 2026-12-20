import sys
import json
from unittest.mock import patch
import numpy as np
import gated,liquid


def run(n,attempt):
    folder = gated.series.ROOT/str(n)/attempt
    base = gated.market
    def add(f,books):
        stats = base(f,books)
        current = liquid.manifest['executed_market']
        actual = {}
        with np.load(folder/'K1.npz') as z:
            prev = z['main_fills']>0
        for k in ('K0','K1','A','B','C'):
            with np.load(folder/(k+'.npz')) as z:
                buy = z['main_fills']>0
                weight = z['main_weight'][buy] if k=='C' else np.ones(buy.sum())
                participation = weight*1e6/current[buy]
                assert np.isfinite(participation).all()
                actual[k] = dict(count=int(buy.sum()),absent=int((prev&~buy).sum()),
                    new=int((buy&~prev).sum()),reduced=int((weight<1).sum()),
                    median=float(np.median(participation)),max=float(participation.max()),
                    above2=int((participation>.02).sum()),above10=int((participation>.1).sum()),
                    above100=int((participation>1).sum()))
        return dict(stats,actual=actual)
    with patch.object(gated,'market',add):
        liquid.run(n,attempt)


def show(n,attempt):
    path = gated.series.ROOT/str(n)/attempt/'result.json'
    stats = json.loads(path.read_text())['market']['actual']
    print('| Книга | Входов | Убрано к К1 | Добавлено к К1 | Снижено | Медиана, % | Макс., % | >2% | >10% | >100% |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for k in ['K0','K1','A','B','C']:
        x = stats[k]
        print('|',k,'|',' | '.join(str(v) for v in [x['count'],x['absent'],x['new'],x['reduced'],
              round(100*x['median'],3),round(100*x['max'],2),x['above2'],x['above10'],x['above100']]),'|')


if __name__=='__main__':
    (show if '--show' in sys.argv else run)(int(sys.argv[1]),sys.argv[2])
