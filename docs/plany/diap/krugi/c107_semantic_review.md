# C107: независимый semantic/complexity review

Финальный вердикт: **SEMANTIC GO**, B1–B4 CLOSED для corrected
draft460 SHA 959aff753c56acb39e983535d8cdc5233500f84f2f6cd114a1329abd99844ac0.
Closing matrix и обязательные следующие гейты — в конце.
Ниже сохранён первичный **NO-GO** предыдущего draft с4blockers.
Это не разрешение R, не независимое воспроизведение fit/денег.
Проверен C107_DRAFT.md SHA256
3fc9c37a52663716c3127cd23cbfc4e7e1cb0d5bbc2464bd4c16840221993944.
Авторский draft reviewer не менял. Параметры/пороги не подбирались.

Прочитаны определения C103, C105, C106, research note C107,
C106_semantic_review и C107 draft. Новых источников/литературных
утверждений нет. Рынки/цены/данные2022+/V/holdout/razbor,
код, fit, финансовые расчёты и тесты не читались/не запускались.
C105 frozen RUN не затронут. Только два назначенных документа.
Отступление: KANON_EXPRESS.md отсутствует в назначенном worktree;
прочитаны CLAUDE.md, polnota/pravki. Журнал/коммит ведёт parent;
reviewer не пишет вне разрешённых двух файлов и не коммитит.

## Содержательное различие и noσ

M1 прогнозирует net восстановления frozen уступки до Z;
M2 — знак whole net исхода принятия новой оценки с иными барьерами;
M3 — сравнительную свежую инвестицию и выход при утрате ранга.
Это три разные заданные политики/экономические предположения.
Переход от mean к probability сам по себе нового источника не даёт:
M1/M2 различаются также price population и удержанием.
M3 ранжирует fitted future own returns; C106 перераспределяет
вклады двух event-books по прошлым closed outcomes, это иная цель.
C105 relative debt/continuation и C103 hourly return — близкие
предшественники; общий return/momentum/value класс остаётся.
Иная политика и иной estimator не доказывают независимую премию.
Обязательная корреляция/полный admission это не заменяют.

Исторический A — scale. Нет forecast σ/variance/tail-risk,
квантильной цели, риск-весов или fit volatility state.
Squared residual loss оценивает условную доходность/прибыльность;
это не прогноз conditional variance. M2 probability>=.65
не гарантирует positive mean; риск честно раскрыт. noσ PASS.

## Уже достаточно определено

- Noon только11:50 positive own bar; не искать удобный новый clock.
  Next own raw open same date <18; div check на fill-date;
  отмена одной бумаги не меняет веса/исполнение остальных.
- Frozen сигналовые Z/A/stop/target; gap entry всё равно fill,
  price-exit только positive close→next own open; H/L не fills.
  Hard-cap/deadline не зависят от будущей ликвидности.
- Paper namespaces отличаются от real позиции и old trade filter.
  M3 широкая counterfactual population разрешена до исхода;
  не нужен будущий joint fill/label17. Actual price population уже.
- label_end после observed exit и закрытия его financial day;
  strict <Jan1 исключает ещё недоступные и пограничные labels.
  Перекрывающиеся кампании допустимы, но не независимы статистически.
  Нельзя объявлять их число независимым размером выборки.
- Model annual pooled17; minimum/no-fit, no old-fit entry;
  active entry-year snapshot immutable, новый no-fit его не заменяет.
- M3 текущие features через старый snapshot разрешены: это frozen
  функция, не frozen inputs. Rank всех17 по F32,ticker; occupied
  topK не заменяются; active rank-exit без entry guard. Несколько
  entry-year snapshots через Jan1 согласованы, caps остаются.
  Rank учит fresh investment, не remaining value; mismatch disclosed.
- Fee .0005side на фактический Δx и вес1/17; нет reweight/leverage.
  .0015 buffer фиксирован, гэп/фандинг не обещает покрыть.
  Основные I/P/ST, DD, цели и gate controls не заменены teacher.

## B1 — primitive peer readiness и atomic noon clock

Сейчас «для них те же W,q,r» и «fresh+ready/definedfeatures»
не полностью отделяют primitive readiness от peer-derived features.
Неоднозначен Cj, если последняя positive quote старше11:50,
а W/q включают более новые закрытые v0 бары. Также нужно исключить
порядок ticker callback при simultaneous11:50 closes/12:00 opens.

Минимальный фиксированный текст: primitive ready задаётся только
past P/A/Q0, same-date last-positive Cj с close_end<=12 возрастом
<=20min, >=6positive prefix bars, определённой C60 по прежнему
11:00 cutoff; W/q берутся из всего closed prefix<=12. Peer
membership не зависит от чужих peer features/fit/guard/позиции.
Сначала атомарно ingest ВСЕ closes с availability<=12, затем
собрать J/score/rank/intents, затем разрешить next12:00 own opens;
цена/объём этих opens не selectors. M3 требует17 primitive-ready
positive11:50, иначе нет rank clock; own stop/caps продолжаются.

## B2 — isolated overlapping unit teacher и границы day book

«Сумма I-net unit x=1» и «остальные cash days не прибавляются»
недостаточно точно задают входной/выходной день cash/funding/DPS.
Полный day reducer может иметь состояние до entry/после exit;
window slicing и отдельная сумма fees дают другой teacher.
Перекрытие нельзя исполнять общей x или делить комиссии между IDs.

Минимальное решение до кода: каждый ID=(centre,ticker,signal_time)
имеет отдельную counterfactual x=0 до own entry,1 до own exit,0
после. Барьеры/quota/прошлая real кампания не мешают другому ID.
Назвать точный included day interval entry-date…exit-date inclusive
и canonical day-boundary state/mark для каждой его даты; применять
полный прежний I-net с точными компонентами и обеими fees.
Дни вне этого интервала не входят. Root уточнил: legacy I-net
может быть nominal price log+div−fees; RF может входить отдельно
в dailycash/Sharpe. Поэтому current draft funding/rate/tax нельзя
подтвердить по названию I-net. Нужен вывод компонентов и точный
mapping nominal net→excess с exposure-weighted calendar RF,
если автор выбирает предложенный root excess teacher до R.
Иначе назвать nominal teacher без ложного funding. Main book прежний.
Author должен подтвердить именно это продолжение main contract;
если I требует иной boundary-context, явно сохранить его в label.
Независимый reducer впоследствии сверяет entry/exit-day decomposition,
а не только итоговый округлённый target. Комиссии main book отдельно.

## B3 — стоимость teacher/evidence сверх стоимости fit

Оценка774144000 bin-updates относится к42base fits и арифметически
согласуется с указанной верхней границей. Она НЕ верхняя граница
всего callback: labels исполняют множество перекрывающихся книг,
подготовку history/prefix/peers, хранение/audit и independent replay.
Дырка после deadline может удержать бумажную кампанию до observed
exit гораздо дольше H; H не даёт жёсткий размер local window.

Нужен нормативный storage/work contract: shared immutable raw/prefix
arrays, каждый ID own sparse fills/day-boundary references; compact
label evidence должно позволять saved-only independent replay всех
нужных bar/day записей, без market reread/repair. Не запускать полную
многолетнюю I.v_dni на каждый ID. Привести верхнюю границу полного
label scanning/storage через Nraw и число кампаний, включая holes,
и сохранить42base/28extraH/42extraablation как у автора,
без придуманного нового счётчика кандидатов.
До R root фиксирует engineering timing/memory acceptance на toy
input, с обеими независимыми реализациями. Конкретный бюджет здесь
не выдумывается; его нельзя выбирать после финансовых исходов.
No-go engineering не разрешает уменьшать train/trees/пул по R.
Это проверка реализуемости конечного workload, не owner timebox
и не основание остановить разрешённое достижение цели.

## B4 — binary64 upstream и точная численная независимость

Integer контракт downstream практически полный: arbitrary ints,
exact rational split improvement, strict >parent, f/k ties, fixed
stage residual, shrink leaf round_even и все32stages. Нет sklearn.
Нужно только явно depth(root)=0, split наdepth0/1, leavesdepth2.

До target ticks есть binary64 teacher/features. «Subtraction/division
в указанном порядке» не фиксирует суммирование VWAP/volume/A
и peer mean; разные reductions могут пересечь bin edge и дать
совершенно иное дерево при одинаковом exact integer алгоритме.
Минимальный фикс: raw sums chronological left-to-right,
peer reductions ticker ascending; inherited P/A/Q0 formulas/order
назвать canonical, не fsum/parallel reassociation/FMA substitution.
Target round_even применяется к конечному binary64 y/δ; overflow
и defined nonfinite — явный invalid/error, не cast/drop/zero-bin.
Сохранить raw y и target ticks; сравнивать decisions EXACT даже
при допустимом финансовом numerical tolerance. Scoring undefined
отдельно от nonfinite corruption, последнюю не скрывать no-op.
Checker сам строит features/bins/hists/splits/targets/label reducer;
reuse авторского fit или prepared target/bin matrix не независим.
Shared raw inputs/accepted constants допустимы как входы, не fit.

## Дальнейший gate

Автор даёт точные вставки B1–B4 без новых порогов/параметров.
Reviewer перечитывает исправленную карточку и фиксирует новый SHA.
Только semantic GO позволит передать parent на prereg fixation;
потом независимые known-answer/mutations/toy engineering gate,
затем отдельное root разрешение historical R. Сейчас всё это
не заявляется выполненным. Текущий review завершён,4blockers open.

## B2 supplied-contract clarification, ещё до corrected draft

Автор передал точную формулу из известного ему main contract;
reviewer код не читал. Она пригодна для закрытия B2 при фиксации
в карточке, но сама по себе не меняет reviewed draft SHA/NO-GO.
Для isolated x_t=1 от entry open до exit open exclusive:
g_t=x_prev*ln(O_t/C_prev)+x_t*ln(C_t/O_t)+.87*x_prev*δ_t,
где δ_t — prepared DPS/C_prev, x_prev — previous ownbar position.
n_d=sum_day(g_t)−.0005*sum_day(abs(Δx)). Это nominal I-net,
внутри него НЕТ RF/funding. Отдельно e_d=max(mean_ALL_ownbars_day
(abs(x)),abs(last position before day)); s_d=k_d/365*cal_d.
Calendar — GLOBAL unionrawdates17, cal_d от предыдущей GLOBAL даты,
first whole bounded calendar=1, без reset на entry/window boundary.
День без own rows: n_d=e_d=0 по supplied P contract.
Если остальные16flat, portfolio excess=(n_d−e_d*s_d)/17;
предложенный UNIT teacher y=sum(entrydate…exitdate inclusive)
(n_d−e_d*s_d), без /17. Все ownbars обеих boundary dates входят,
включая flat intraday bars; вне этих дат exposure0, cashbaseline нет.
Exit-date e_d может остаться>0 после exitopen по правилу P max:
это именно contract opportunitycost, не intraday borrowing claim.
Full boundary context/C_prev и global cal наследуются из bounded
frame, каждый overlap ID отдельно; next-midnight availability
охватывает весь exit-day n/e. Такое исправление до R допустимо,
main financial book не меняет, требует revised exact draft review.

## Повторное полное чтение corrected draft457: SEMANTIC GO

Текущий финальный вердикт **GO по определениям** для SHA256
 a914c24d937335511a66e8120805a020f1fe7e3d9a280ab73f8d0706c53b9059
файла kartochki/C107_DRAFT.md,457строк. Начальный NO-GO выше —
история предыдущего SHA, не текущий вердикт.

Closing matrix:

- B1 CLOSED: primitive-ready не рекурсивен, Cj=last-positive,
  W/q fullclosedprefix; atomic11:50 closes→decisions→12opens.
- B2 CLOSED: root принял UNIT EXCESS teacher до R. Явные g/n/e/s,
  nominal I-net без funding, RF отдельно через P; /17 mapping,
  GLOBAL calendar без window reset, full boundarydates и isolated
  overlap IDs. M2 учит positive excess. .0015 — дополнительный
  post-fee/RF margin, неверное fee+buffer объяснение заменено.
- B3 CLOSED: bound полного label workload и compact saved evidence,
  sourcearrays once, sparse individual dayrecords, local reducer
  с previous context и обязательным whole-history reference proof.
  <=8own dates/window опирается на H<=4: до deadline максимум7
  календарных дат, после deadline до first observed capfill нет
  промежуточных own bars; его дата добавляет максимум одну.
  Многомесячная missing gap не увеличивает ownbar bound.
  Feasibility gate не подменён runtime обещанием/owner timebox.
- B4 CLOSED: raw prefix leftfold/mean-sign order, pinned inherited
  standard history semantics, nonfinite scoring ERROR, overflow
  conversion ERROR, explicit depth0/1/2; exact integer fit unchanged.

Закрыто4/4 semantic blockers. Параметры, шесть центров и финансовые
ворота по R не подбирались. Shared sklearn/author-fit независимостью
не считаются. Checker должен независимо получить teacher/bins/fit
из saved rawfacts и accepted numerical contract; author prepared
label/bin matrix не заменяет independent reproduction.

Обязательные следующие implementation gates до исторического R:
matched fullreference↔window teacher/day-components и P-minus-cash
mapping; integer ties/round_even/exact masks; annual cutoff/future
mutation; sparse gaps/exitday/globalcal/overlap; complete model and
saved-only provenance. Они здесь НЕ запускались и НЕ отмечены PASS.
Root prereg commit, independent synthetics/mutations/feasibility и
отдельное root historical GO остаются обязательными.
Смысловая независимость премии/достижение цели не доказаны;
noσ PASS сохранён. GO относится только к зафиксированному SHA.

## Финальная prospective support поправка root: GO draft460

Root до prereg/107market/fit выбрал minimum train1000 вместо2000.
Прочитаны обе изменённые строки и полный новый rationale; class
minimum200/200, minleaf100,32trees и all-years/primary не менялись.
Это изменение statistical support model до наблюдения pool/outcome,
а не доказательство достаточности данных/стабильности predictor.
1000=2.5×4×100 — инженерное обоснование, не эффективный sample size
для коррелированных overlapping labels. No-fit возможен и остаётся
обязательным; никакого обещания положительного2015 этим не даётся.

Контроль неизменности остального текста: потоковый reverse двух
точных замен minimum+rationale в предыдущий текст дал SHA256
 a914c24d937335511a66e8120805a020f1fe7e3d9a280ab73f8d0706c53b9059,
совпавший с полностью прочитанным draft457. Файл не переписывался.
Текущий `wc -l`=460; `shasum -a256`=
959aff753c56acb39e983535d8cdc5233500f84f2f6cd114a1329abd99844ac0.
Финальный **SEMANTIC GO** относится к этому SHA; B1–B4 CLOSED,
новых blockers нет. Все независимые synthetic/mutation/whole-window
и P mapping/feasibility проверки и отдельное root historical GO
по-прежнему обязательны. Здесь только текстовый review, не R GO.

## Root pre-R clarification: generic YearY and pinned environment

Root разрешил до sourcefreeze исполняемый generic YearY helper:
central_result(...,years=None) выводит наблюдённые годы>=2015,
или использует явный declared policy_years. R production остаётся
EXPLICIT2015–2021/42basefits и source<=2021-12-30. Generic helper
не является новым V producer/reader; permitted fake2022 fixture
проверяет strict cutoff, а saved R verifier сохраняет семь fixed years.
Proof environment требует exact python/numpy/pandas/pyarrow/numba
до ETL. Нового estimator/порога/источника/financial gate нет.
Semantic GO сохранён для final C107.md root addendum SHA256
be152a458a5a2412f2048fc824e39cb38e47c0587c5132ef8f4de5d1116e2838.
DRAFT460 и его прежний SHA не переписывались. Это не historical GO.
