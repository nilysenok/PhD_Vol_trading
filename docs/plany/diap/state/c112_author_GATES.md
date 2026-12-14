# C112 author generated-only implementation gates

G1 CHECK: MANUAL full FINAL344/task/freshreview/research/FINAL110,
CLAUDE/polnota/data/proverka/statistics and previously read mutations.
EXPECT: root activation c63eadeca after FINAL4403994b9; new c112 only,
no old109/110/111/shared/test changes; actual quotes/counts/R/V denied.
EVIDENCE: FINAL344/task/FINAL110406/freshreview/research fully read;
rules read, mutation catalogue fully read in current author session.
Root activates generated-only; old109publisherfix remains frozen.

G2 CHECK: MANUAL exact API/schema agreement with c99_check BEFORE code.
EXPECT: source110 per-role, independent actions/books, shared ETL/I/P
disclosed; freeze/WAIT/decisions/modes/caps/0model and empty schemas.
EVIDENCE: см. итог ниже.

G3 CHECK: python3 -m pytest tests/diap/test_c112_research.py -q
EXPECT: all6 causal predicates/guards/nativeburn/close-before-open,
no-replacement/expiry/cap/v0/gaps/div/warmup/currentcorrupt mutations;
fit0/teacher0, futurevalid invariance, no unexpected models fallback.
EVIDENCE: см. итог ниже, author never writes tests.

G4 CHECK: same checker suite genuine both-role generated production.
EXPECT: >=21pastdates warmup->native source->all6positiveactions->
independent books, sparse17 and all-empty valid7yearframe; both8/14
persist/readers/compare238positions/source/decisions/caps/fees/money.
All6+9metrics/7years/R1/R2/W5/gates even empty; emptycalendar ERROR.
EVIDENCE: см. итог ниже. No actual source/fit/ETL/R authorization.

G5 CHECK: generated source-proof producer and standalone saved audit.
EXPECT: two closures/tests/facts/goals/env before==after, durable
START before callback caches; ERROR/INTERRUPTED fsync+propagate;
exclusiveOUT/fullinventory/typed publication/no repair/no hidden source,
executor/fit/ETL in saved verifier; <=500file/<=60function.
EVIDENCE: см. итог ниже. One full wave after targeted/freeze coordination.

G6 CHECK: root personal CURRENT CHECK, sourcecommit and separate GO.
EXPECT: root owns commits; no actualR/V before new explicit approval.
EVIDENCE: при открытии листа NOT AUTHORIZED. Generated-only implementation active.

## Дополнительная синтетика G3 перед допуском

CHECK из корня с PYTHONPATH=docs/plany/diap/krugi, python3
```python
import numpy as np
import pandas as pd
from c112_generated import markets
from c112_book import central_result as author
from c112_independent_book import central_result as own
for run in (author,own):
 for name in ('C112:S5-1','C112:S6-1'):
  full=markets(sparse=True)[0]
  def take():
   return run(full,name)['views']['primary']['tables']
  a=take()
  day=pd.Timestamp('2015-01-06')
  b=full['bary']['AFLT']
  ix=b.index[b.vremya.dt.normalize()==day][0]
  b.loc[ix,'div']=.01
  full['stavka'].loc['2020-01-01':]+=.01
  c=take()
  for key in ('decisions','ledger','waiting'):
   pd.testing.assert_frame_equal(a[key],c[key],check_exact=True)
  d=a['dni']
  delta=c['dni'].net-d.net
  np.testing.assert_allclose(delta,np.where((d.ticker=='AFLT')&(d.den==day),.0087,0.),rtol=0,atol=2e-12)
  assert abs(delta.sum()-.0087)<2e-12
  assert not a['rate'].equals(c['rate'])
  print(run.__module__,name,delta.sum(),'PASS')
```
EVIDENCE 4 PASS, во всех случаях сумма разностей 0.0087.
Только сгенерированный рынок, ненулевая выплата на первом баре
после переноса. Меняется также будущая ставка в тестовом массиве.
Здесь проверялись решения и дневная книга, не проверка подлинности
источника ставки. Этот CHECK отдельный от матрицы pytest.

## Итог проверки реализации

G2 API и схемы проверены на обеих ролях. Время согласования до
начала старого прототипа не подтверждено. Root принимает отклонение
по хронологии с независимой проверкой всех фактических контрактов.
G3–G5 PASS. Обе полные фикстуры, ошибки и сохранность описаны
в krugi/c112_author_verdict.md. AST максимум 382 строки и 51 на функцию.
G6 личный повтор PASS, разрешение на исторический запуск отдельно.
own04 126 PASS за 83.33 с, SHA256 06953f59ef78329e6f369e6f18782085758f218e840ef91f869a6e563ddacbc5
parent02 126 PASS за 85.51 с, SHA256 85f71fe113e8f88480be17cdcf88a969cf12e0689e714a2000a67e746dfdd9c4
