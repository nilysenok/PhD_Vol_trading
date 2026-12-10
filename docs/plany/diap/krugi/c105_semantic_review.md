# C105 — независимый semantic review до реализации/истории

Прочитаны все447строк основной C105.md и c105_design_GATES.md.
Усечённый первый вывод дополнен прямым чтением всей S5-3/S6-1.
C105 код/рынки/fit/тесты не запускались. R104числа дизайнеру
не передавались. Связанные57файлов C104 не менялись.

Вердикт: условный GO после четырёх небольших предсчётных
уточнений ниже; до них не начинать реализацию/fit/историю.
Параметры, пороги и механизм-контроли менять не требуется.

1. Состав J у S5-1/S6-3. Минимум8 задан, но не сказано явно:
   берутся ВСЕ остальные доступные fresh+ready бумаги первого
   qualifying decision либо произвольные8из них. Разные J
   дают разные median/входы. Рекомендация: все qualifying peers
   этого момента, deterministic ticker order только для журнала;
   frozen membership без последующего добавления/замены.
2. S5-3: сортировка последнихNclosed episodes. Эпизоды перекрыты,
   более ранний entry способен завершиться позднее нового.
   Выбор по entry или label_end различен. Зафиксировать порядок
   eligible whole episodes до проверки finite и стабильный tie-break,
   например(label_end,paper-entry,signal-index) и взять tailN.
   Это предсчётный выбор определения, не результат оптимизации.
3. S5-3: unsupported cells против глобального finite-table guard.
   При n<5 задано V=0/stop, но Q=mean(empty) не определён;
   фраза «table неfinite→fitinvalid» может сделать ВСЕ fits invalid,
   ведь(k0,b0) при R1-cross вообще не наблюдается. Явно задать
   unsupported Q=0,V=0,n=фактический finite count, policy=stop;
   отсутствие поддержки само по себе не invalidates whole fit.
   Любой неfinite F/g в уже выбранном structural-closed episode
   всё равно invalidates fit без dropna/добора; g=0 — полноценное
   наблюдение, не исключается. Supported computed values неfinite
   также invalid. Active frozen-fit не заменяется новым no-fit.
4. S6-3 mechanism ablation: после удаления peers/J/B не определено,
   сохраняет ли «инициализация» момент центра с>=8peers или
   становится первым own positive decision после11 с own baseline.
   Первое оставляет peer-зависимый selection-clock, второе полностью
   own-only. Зафиксировать одно до R; для заявленного удаления
   peers естественнее второе. Событие не на init-bar, как у центра.

Остальные определения причинно исполнимы и согласованы:
- Peer close_end<=decision включительно, same-date/fresh20мин,
  без будущей общей торговой сетки; равные close_end должны давать
  одинаковые quotes независимо от порядка обработки тикеров.
- Дневная виртуальная entry-машина отделена от active frozen
  campaign/J/P/A/fit. Stale J не лечится новыми членами; stop/cap
  работают при undefined peer statistic. Независимые fills1/17,
  cash не перераспределяется между заполнившимися бумагами.
- HMM — фиксированный forward фильтр знаков, без EM/Viterbi/
  smoothing/variance. Это forecast направления внутри авторской
  модели, не forecast-vol и не эмпирическая вероятность прибыли.
  First nonzero sign и восемь последующих переходов различены;
  равенства/v0 не обновляют posterior/счётчик, price barriers
  на positive equal-close всё равно проверяются.
- Bellman использует gross-return liquidation-open rewards,
  closed whole episodes и strict label_end<midnight fit-date,
  не рыночную variance. Actual cap-fill/terminal-open обязателен;
  неизвестный terminal на правом краю не failed label. Fk
  неизвестен во время decision, но reward служит лишь историческим
  closed label, не доступным live feature. Terminal next-state
  V=0 per transition, а не восстановление после S1-stop.
- S6-1 j — позиция old/middle/new каждого собственного окна;
  F[h-1]^j исторический, не recomputed новым окном. Four exact
  positive-Q hours, missing slot breaks chain. Hour-ending v0
  обновляет агрегат, но не исполняет/не переносит старый price-exit.
- S6-2 T включает rawv0, W даёт ему0веса: явное исключение для
  агрегатов, не новая цена исполнения. Номинальный clock-TWAP
  при пропусках не заявляется. Arm и event разнесены.
- S6-3 baseline11 immutable по closed-prefix, late backfill
  запрещён; di_prev исторический previous raw prefix. Guard
  di<gi<B задаёт own-price/VWAP catchup, не условную прибыль.

Все новые численные параметры честно помечены авторскими
априорными устройствами, а не точными опубликованными настройками.
Матрицы/HMM odds/min8/N/min60/min5/12nodes не подбирались.
Нет смешения литературы и эмпирического измерения; классы известны,
экономическое родство с momentum/relative-value/robust trend
не скрывается. Новизна — конкретная причинная формализация,
не доказанная независимая премия. S5-2 сильнее зависит от общего
знакового режима, Pivot задаёт eligibility/exit и не создаёт сам
posterior; не следует называть это чистым Pivot price-source.
S5-1 явно Pivot-coordinate, S5-3 явно R1-event; S6 все требуют VWAP.

Механизм-контролей ровно6, заранее заданы, только survivors и
не кандидаты. Они не дают права выбрать удачный ablation вместо
центра. Гейты/size1/fourviews/unit/warmup/комиссия прежние;
особенно full finite/schema/metadata/independent replay нужны
даже при0trades. Вопросов «продолжать ли» не требуется.

## Финальный повтор после четырёх решений parent

Semantic PASS: точные правки458строчной C105 и designGATES
прочитаны повторно. J=все fresh-ready peers при min8;
Bellman tailN после ascending(label_end,entrytime,stableID),
где ID=(ticker,signal-time); unsupported n<5 Q=V=0/STOP,
не invalid whole-fit, выбранные badF/g всё равно invalid
без dropna/добора, g0 и нулевой reward включены. Own-only
S6-3 ablation инициализируется первым own positive decision
строго после11 с собственнымbaseline, событие позже init,
без сохранённого peer-clock. Параметры/гейты не менялись.
Все четыре операционные неоднозначности закрыты до реализации.
Это GO смысловой предзаписи, не положительная синтетика и
не разрешение истории/fit. C105 code/market/fit0. R104числа
дизайнеру не сообщались; frozen57C104files не менялись.
