# Проверка на неполной сетке C121

Дополнительная синтетика с фиксированным seed до основного CHECK.
Первая сборка искусственной рамки без c105_rate_evidence дала
KeyError при публикации. Ниже рамка с полными метаданными ставки.
Реальные данные не использовались. Повтор из корня gl3-v-diap

```sh
python3 - <<'PY'
import sys
sys.path.insert(0,'docs/plany/diap/krugi')
from c121_generated import markets
from c121_pipeline import central_result,SourceCache, CENTRES, DIAGNOSTICS
from c121_saved_policy import verify_policy
from c121_independent_pipeline import central_result as own, SourceCache as Other
from c107_book import prepare_market_boundary
import numpy as np,pandas as pd
full=markets()[0]
rnd=np.random.default_rng(20261214)
raw={}
for t,b in full['bary'].items():
 b=b[['vremya','open','high','low','close','volume','div','zapret_div']].copy()
 b=b.loc[(rnd.random(len(b))>.13)|(b.vremya.dt.hour==11)].reset_index(drop=True)
 b.loc[rnd.random(len(b))<.08,'volume']=0.
 b['zapret_div']=rnd.random(len(b))<.13
 raw[t]=b
market=prepare_market_boundary(dict({k:v for k,v in full.items() if k not in ('setka','dni')},bary=raw))
ac,ic=SourceCache(),Other()
for n in CENTRES+DIAGNOSTICS:
 a=central_result(market,n,cache=ac)['views']
 i=own(market,n,cache=ic)['views']
 for k in a:
  v=a[k]; ta=v['tables'];tb=i[k]['tables']
  d={t:b.reset_index(drop=True) for t,b in ta['positions'].groupby('ticker')}
  verify_policy(ta,v['metadata'],d,n,k)
  for key in ('actions','ledger','modes','decisions'):
   assert sorted(ta[key].itertuples(index=False,name=None))==sorted(tb[key].itertuples(index=False,name=None)), (n,k,key)
  for key,fields in [('positions',['ticker','bar','position']),('dni',['ticker','den','net'])]:
   def arr(t):return t[key].sort_values(fields[:2])[fields[-1]].to_numpy()
   np.testing.assert_allclose(arr(ta),arr(tb),atol=2e-12,rtol=0.)
  print(n,k,len(ta['ledger']),ta['actions'].action.value_counts().to_dict(),len(ta['modes']),flush=True)
PY
```

Команда завершилась с кодом 0. Все 12 книг совпали.
Решений add 98/54, renew у второго правила 45/22.
Смены режима у третьего правила 20/10. У S5-3 было 27
отмен из-за запрета покупки, у S6-3 их было 20.
Проверены позиции и дневной net с допуском 2e−12, решения,
действия, исполнения и режимы точно. Доказательство относится
к сгенерированным данным. Два обычных CHECK обязательны.
