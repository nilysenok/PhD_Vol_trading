# A: практический повторный расход кода

Проверены только исходники и названия/тела искусственных тестов; новые данные,
численные архивы, закрытые метрики и импорты старых загрузчиков не открывались.
Это карта повторного использования для A_DESIGN/A_ESTIMATION, не реализация
и не подтверждение нового estimator. Текущий A — joint penalized MAP, не
независимые ML-головы по горизонтам.

## Ближайшие математические предшественники

| Код и существующий тест | Что пригодно | Что не является готовым A |
|---|---|---|
| [v4_e_kalman.py](../../../../models_v2/s11/v4_e_kalman.py): `filt`, `nll`, `fit_rho`, `b_from_state`; [test_v2_v4_e_kalman.py](../../../../tests/test_v2_v4_e_kalman.py) | Innovation residual/variance/logdet, исключение diffuse первого наблюдения, lognormal mean; known-answer и future/smoother mutation fixtures. | Скалярный local-level для log(RV/F0), концентрированный по r likelihood и отдельные оценки/стягивание rho. Нет общего masked dense R и совместного состояния 17 имён. Старые bounds/clip/инициализацию в A не переносить. |
| [state592.py](../../../../models_v2/gl3v/gibrid/state592.py): `fit`, `posterior`, `update`, `forecast`; [test_state592.py](../../../../tests/gl3v_gibrid/test_state592.py) | Проверки covariance/нулевой дисперсии, positive lognormal expectation, missing observation и causal boundary fixtures. | `fit` — NNLS вариограмм; `posterior` — assumed-density exponential-observation tilt с quadrature. Это другой observation law, не Gaussian log-RV innovation likelihood A. |
| [queue728.py](../../../../models_v2/gl3v/gibrid/queue728.py): `replay`, `features`; [queue729.py](../../../../models_v2/gl3v/gibrid/queue729.py): `loading`, `shared`, `effects`, `prices`; [test_queue729.py](../../../../tests/gl3v_gibrid/test_queue729.py) | Dense-vs-rank-one identity, sign/permutation invariance, строго одинаковые physical donor dates и prefix counterfactual. | COMMON729 добавляет contemporaneous rank-one conditional correction к заданному state592. Общий factor не обучается и не переносится во времени как joint latent process. Это близкий механизм, но не готовый temporal MAP. |
| [filter558.py](../../../../models_v2/gl3v/gibrid/filter558.py): `calibrate`, `filter_before`, `moments`; [test_filter558.py](../../../../tests/gl3v_gibrid/test_filter558.py) | Emit-before-update, missing не сжимает персональную ось, conditional-Gaussian known answer. | Моментная калибровка AR/loading и отдельные working features; не full masked innovation objective. |
| [krug525_527.py](../../../../models_v2/gl3v/gibrid/krug525_527.py): `posterior`, `signals`; [transfer527.py](../../../../models_v2/gl3v/gibrid/transfer527.py): `centers`, `fit`; тесты `test_break525.py`, `test_transfer527.py` | Постоянный сдвиг против одиночного импульса; immutable donor bank до transfer и исключение собственного получателя. | Фиксированное 22-session окно и static slope sharing; не Kalman process, не joint likelihood. Нельзя назвать тот же механизм новым только из-за общего параметра. |

Поиск `MEM` требует осторожности: [t2s6/mem.py](../../../../models_v2/gl3v/t2s6/mem.py)
содержит сборку raw/loss tables, а не multiplicative-error recursion;
`memory517.py` — статическую residual calibration. Это не готовый positive MEM.
В просмотренных близких модулях такого reusable estimator не найдено;
это не доказательство отсутствия всех MEM-реализаций проекта. A_ESTIMATION
оставляет MEM вне кандидатов, поэтому расширять поиск/реализацию сейчас незачем.

## Что сохраняем без нового каркаса

- [Provider](../civil_provider_production_runtime/provider.py): `advance`, `rows`,
  `past`, `prefix_audit`; typed FIT/ISSUE barriers, receipts и prefix digest.
  [Sessions](../civil_provider_production_runtime/sessions.py) остаётся label-side:
  полный будущий session calendar не передавать в process fit/features.
- [AnnualState](../../../../models_v2/gl3v/gibrid/own_lj_prod_state.py) даёт
  образец immutable cut parameters и atomic append-only replay. Его state law
  не подменяет A; при общих состояниях обновляется весь joint vector один раз.
- [options_native841.py](../../../../models_v2/gl3v/gibrid/options_native841.py):
  `native`, `verify_frame_keys` — уже проверенные h/name/date/LJ joins.
  Использовать через действующий разрешённый adapter; старые 527/729 wrappers
  и их full/T2019 caches не становятся новым источником по факту наличия файла.
- [own_lj_io.py](../../../../models_v2/gl3v/gibrid/own_lj_io.py): `packet`,
  `store`, `manifest` и [codec839.py](../../../../models_v2/gl3v/gibrid/codec839.py)
  для deterministic serialization. Формат дополнить полями A, не новым ledger.
- [options_quality_math841.py](../../../../models_v2/gl3v/gibrid/options_quality_math841.py):
  `score`, `decisions` и независимый `review_841_quality/reserve_reference.py`
  сохраняют M17/masks/thresholds. Новый candidate label не требует новой метрики.

## Минимальный новый численный участок после design freeze

Нужны только joint transition/measurement construction, masked Gaussian
innovation loglikelihood + original-coordinate MAP gradient, deterministic
diagonal/full solves и point-mean/clock-tail integration. Существующий static
Decimal-ridge head не является этим objective. Перед историей достаточно
искусственных dense batch-Gaussian vs sequential likelihood/mean, mask/order/
prefix invariance, finite-difference gradient, null embedding, sign gauge,
stationary iid reduction и неотрезанной tail-bound проверки. Оценивать
global optimum по одному малому gradient нельзя.

θ оценивается один раз на calendar cut и обслуживает все 17 × 3 задачи:
до двух solves (diagonal + full), а не 54 × 2. Совпадающие full/T2019 cuts
могут разделить результат только при тождественных past receipts/source
version, positive/missing mask, initialization statistics и procedure key,
доказанных prefix SHA. Сам tag, query end или hash полного файла не доказывают
равенства прошлого. 54 packets не означают 54 fit; число уникальных cuts
сейчас не проверялось. Последующий issued-state replay имеет отдельный
receipt-prefix key и не переиспользуется по одному лишь parameter-fit key.
