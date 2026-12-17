# Per-task hybrid: независимый pure/static review

Область — manufactured inputs, без source, archive, actual fit или качества.
Прототип принимает51 заданный Policy; он НЕ обучил51 оптимальный набор
признаков/памяти/параметров и не является результатом выполнения целей.

## Правильная математика действия

Для fixed ray f(w)=H152·exp(wb), w∈[0,1), и ratio r в [l,u]
worst-case QLIKE difference равна r*(exp(−wb)−1)+wb, где r*=l при b>0
и r*=u при b<0. Barrier κ[−ln(1−w)−w] даёт derivative
b[1−r*exp(−wb)]+κw/(1−w), strictly positive second derivative.
При derivative0≥0 оптимален H152; иначе единственный внутренний root.
Положительная доля anchor сохраняется. Без OWN_ERROR каждый action остаётся
в геометрическом hull H152/одного эксперта; выбор среди них hull не расширяет.
OWN_ERROR=H152*rhat — прямо объявленная conditional calibration старой опоры,
которая может выйти за hull банка; это не новая информация само по себе.

`action_reference.py` независимо решает derivative через Brent и считает
max по обоим interval endpoints:45 invented cases PASS (≤1e−12), включая
направления вверх/вниз, uncertainty span1, разные barrier и hull.

## Содержательные ограничения

Risk — условный Y/H152, а не ledger компетентности каждого эксперта.
Способность выбрать expert зависит от того, содержит ли given context
нужную информацию; само наличие51 разных карт Policy это не доказывает.
Cluster pooling учитывает общий market-target block и horizon overlap,
но выбранный uncertainty явно CLUSTER_PROXY_NOT_CI: нет nominal coverage,
causal sharing claim или защиты от смены режима/selection error.

H152 отсутствует → forecast unavailable, не L_J substitution. LATE сравнение
held09 action с H152 математически возможно при заявленных source clocks;
это не доказательство09 availability H152 или сопоставимого исторического
архива. К14/LG/H152 не переобучаются. Никакого выбора policy/семейства по
full2018 descriptive результату или допуска по toy здесь нет.

## Final correctness ACK: только pure prototype

Замечания исправлены: stored context — float tuple, anchor/receipt snapshots
скалярные; public views/policy map readonly; semantic(task,origin,branch)
уникален даже под другим ID. context_size/1D/feature bounds фиксированы;
I09_HELD имеет available stamp≤origin I09. Строгая maturity target<origin,
known receipt/version/branch/anchor-group compatibility и no-H152 fallback
сохранены. Непришедший/непригодный anchor даёт unavailable, не L_J.

No-peer prior больше не опирается на raw row mass: effective cluster proxy
строится по max kernel weight market block, поэтому повтор одинакового
physical target не создаёт независимую поддержку. Это исправление proxy,
а не доказательство корректной uncertainty interval или pooling benefit.
Primary synthetic + review_synthetic прошли с -Werror: immutable snapshots,
duplicates/schema/I09, mature/future poison, direct OWN_ERROR beyond hull,
same-target/peer block duplicates и все51 given maps. Независимые45 convex
ray/Brent/hull cases также PASS; ни одного фактического source/fit/score нет.

ACK означает исправность заявленных pure интерфейсов, не обучение51
оптимальных политик, source authorization, квалификацию банка или hybrid
admission. Карта обучения/выбора политик и matched DEV остаются будущей
отдельной задачей; full2018 descriptive не должен выбирать семейства/HP.

Проверенные code bytes:

- `ledger.py`: `e6f939b87fc63a8e47d24ca54321ef5318fc3cda2baeb28e09a7be652ec02f2a`.
- `controller.py`: `dd88792c6429d297205d3f945236d02bab226ce54e64c28a138a7b72b9310176`.
- `risk.py`: `14ac36c4e2925196e1f6bda618b32f680d770f41030d43667766dae280dbd510`.
- `synthetic.py`: `03cdeef2904988bd6f7901b2c5ed3b42885c2b43de2dce0c9354643d63fc1197`.
- `review_synthetic.py`: `42115ff2c5f6177eaca36269b5664fc345d54d4edd7bbae7b8412b65d99a43d2`.
- `action_reference.py`: `7768162c76ead4aa703d11fe89316f99f092053dd22bb08211b63d598639c600`.
