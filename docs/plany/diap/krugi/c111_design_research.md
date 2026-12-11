# C111 — конечное исследование дизайна, до карточки

Статус: одна рекомендация для fresh semantic review; НЕ GO к коду/R/V.
Рекомендуется проверить покрытие и распределение **(W,A)** при прежнем
источнике C110, а не ещё один signed-count predictor. Это адаптация
objective/admission, не новый экономический источник или доказанная премия.
Основная метрика, деньги, дни и комиссии не меняются. Три направления
сопоставлены ниже; только первое доведено до конечного эксперимента.

## 1. Область и свидетельства

Полностью прочитаны определения FINAL C107–C110; прежнее полное чтение
C107/108 использовано повторно при совпавшем SHA. Разрешённые R-only
c105_report/c106_report/c107_report использованы только для формулировок
гипотез и primary failures. Все шесть центров каждого из этих кругов
не прошли первичные ворота; из этого НЕ следует, что ещё один W/A gate
исправит Sharpe/DD/доходность. Причины не сводятся к winning-day.
Per-ticker A/W этих результатов не извлекались и не восстанавливались.

Scope disclosure: при чтении разрешённой R-сводки был виден один
служебный скаляр старой R-трассы. Он не использован для выбора/порогов;
абсолютная price-blindness не заявляется. Рыночные файлы, V и ссылочные
legacy-V материалы не читались; новых labels/counts/fit/денежных книг нет.

SHA входов, metadata-only чтение текущих bytes:

| Файл | SHA256 |
|---|---|
| C107.md | be152a458a5a2412f2048fc824e39cb38e47c0587c5132ef8f4de5d1116e2838 |
| C108.md | 062ad8d97d4de1227e93827dad54bdec037847453458d058c189070a4b897109 |
| C109.md | facac10d9433279b300c43ace7af2e8699714a8feba0aed580bbee0bfdf860f0 |
| C110.md | 7e361f3e098c88d8b1951dc5d31760f44342388eb00f40f9fa4377e269eb1111 |
| c105_report.md | 54926b786f59ea2abc73a2cdb3f5e5400d2419e77b7e364fec7db77d4e5e3aaa |
| c106_report.md | 37a997a7976ebf5d17d17f0ea16e724cfd16ae4f14036114e60db9b31a1890c3 |
| c107_report.md | 03ac676965c48a4f137e3497422911119f8e3b3fa507bca547e20d90ae69dd00 |

## 2. Что именно требуется улучшить

Primary wins = (1/17)Σ_i r_i, r_i=W_i/A_i при A_i>0, иначе0.
Это не pooled ΣW/ΣA, не доля выигравших кампаний и не U=2W−A.
Например, U=1 у (W,A)=(2,3) и (3,5), но ratios2/3 и3/5 различны;
для S6 goal .614 величины W−.614A имеют разные знаки.
Для равновероятных (2,2),(0,4): E[W/A]=1/2, E[W]/E[A]=1/3.
Это арифметические примеры, не утверждение о наблюдённой поддержке.

Фильтр может повысить качество активных бумаг и ухудшить mean17:
(.8+.8)/17 > (.9+0)/17. Нулевые A не удалять из знаменателя17.
Покрытие не оправдывает покупку с отрицательным ожидаемым RETURN.
Кроме того, U перевешивает длинные кампании: (2,2) имеет U2/ratio1,
(4,5) — U3/ratio.8. Новая teacher должна сохранять оба целых W,A.

## 3. Три содержательно разные идеи и границы новизны

1. **Admission с учётом покрытия:** предсказывать joint (W,A) исходного
   SOURCE/B0 paper; решение зависит от строго прошлого actual W_i,A_i
   и положительного RETURN. Отличие — вклад в ratio/покрытие вместо
   C109/C110 Ucount; источник и partial pooling заимствованы из C110.
   Не новый breakout, не новая премия и не улучшение от другого λ.
2. **Окончание кампании:** common-original-entry paired KEEP/EXIT teacher
   для (Y,W,A), выбирать продолжение по денежной полезности и day-ratio.
   Экономическое действие другое: прекращение уже занятого капитала,
   а не admission. Но это близкий повтор C108 continuation с заменой
   objective, НЕ новый источник. Нужны общий prefix, sunk fees/RF,
   nonlinear exposure и labels до общего закрытого endpoint. Сейчас
   не рекомендован: добавляет stopping feedback и усложняет аддитивность.
3. **Синхронность исходных событий других бумаг:** различать собственный
   volume-qualified breakout при уже закрытых аналогичных peer events
   и одиночный event. Одинаковые own X4/price-breadth могут сочетаться
   с разной peer volume-event историей; экономическая гипотеза — общее
   принятие цены против локального импульса ликвидности. Это новый
   контекст, но родственен C105 peers/C107 breadth/C109 transfer, не
   доказанная новая премия. Сейчас не рекомендован: readiness/quorum
   могут ещё уменьшить покрытие; пришлось бы отдельно фиксировать clock.

C110 fixed-source/dual/shrink/volume-clock уже покрывает смену estimator,
source и времени выхода. Их комбинацию не считаем четвёртой новой идеей.
Далее только идея1, по одному научному кандидату S5 и S6.

## 4. Конечный prospective card: coverage-aware joint day counts

### Неизменные источник, деньги и исполнение

Наследовать FINAL110 sections2–6 SOURCE/B0/X4/IRAO/rate/dividend/frame
без нового источника/peer-feature/прогноза σ. Те же17 бумаг, x∈{0,1},
вес1/17, I/P/ST, .0005|Δx|, tax, GLOBAL dates и primary gates.
Raw financial grid — все прежние bounded observed M10; standard history
Mon–Fri10–18:59, строго завершённые даты. S5 R3/volume2 и S6
Wstd+.6A14/volume3, прежние readiness/окна/первый event/quota/X4.
Источник выбирается до model/current guards; reject не заменяет event.

Next existing OWN open>=close availability, same signal date,<18:00;
div-ban/cap priority прежние, на v0 open исполнение допустимо.
B0 exit S5 next Mon–Fri10:30, S6 next Mon–Fri10:10, hard6 прежний;
first observed open>=deadline, без знания будущего наличия/цены бара.
Нет learned exit/stop/add/rank/reallocation; правая граница — mark.
После actual exit разрешён следующий actual entry ТОЛЬКО на дате
строго позже exit-date, включая gap/weekend/первый observed exit.
Это явное правило FINAL110§4; новая проверка обязана доказать его
исполнение, а не предполагать по обычной сетке. Старые карты не менять.

### Whole-paper teacher и закрытие

Один прежний immutable SOURCE/B0 paper pool/стратегию; paper x1,
полный entryday…observed-exitday INCLUDED, prepared prevclose/x/DPS.
В canonical I day n_d=nominal price+DPS−actualfees, RF внутри n нет;
e_d=max(mean_ALLownbars_date|x|,|lastownx_before_date|).
Отсутствующая own дата: n=e=0; cal_d=d−prevGLOBALdate, first Kdate1.
a_d=1[e_d>0], w_d=1[e_d>0 AND n_d>0]; A=Σa_d,W=Σw_d.
Y=Σ(n_d−e_d*(corrected annual_rate_d/365)*cal_d), unit без/17,
порядок reductions ровно110. Active zero net увеличивает A, но не W.
Целые W,A без деления/клиппинга; Yticks прежний round_even(Y/1e−8).
Любые наблюдённые целые 0<=W<=A допустимы: НЕ фиксировать A∈2…5
без отдельного универсального доказательства raw/gaps/weekend/cap.
Использовать exact sparse histogram всех состояний, без усечения хвоста.

Pending/unfilled/rightmark не closed zero labels. label_end —00:00
следующей календарной даты ПОСЛЕ observed exit-date; label_end<CUTOFF.
Сначала structural eligibility/purge, потом finite validation выбранных
defined rows; future corruption не портит прошлый snapshot. Undefined
warmup excluded с причиной; selected defined bad=>ERROR, не skip/COLD.
Y и histogram имеют SAME IDs/order(signal_time,ticker,sourceID).
Overlapping counterfactual papers разрешены как train opportunities,
но их outcomes зависимы; это не независимые actual кампании/дни.

### Одна модель, фиксированная калибровка

Заимствовать C110 M2 cells c=(1[volume/Vbar20>=4],1[(C−L*)/A14>=.5]),
λ100 и N>=1000 whole closed papers стратегии, без fit bins/CV/ranking.
Для каждого состояния k=(w,a), exact counts N_k,N_ck,N_ick:
P0(k)=N_k/N;
Pc(k)=(N_ck+λP0(k))/(N_c+λ);
Pic(k)=(N_ick+λPc(k))/(N_ic+λ).
Support — union ВСЕХ eligible observed k, точные рациональные числа.
Пустая cell использует prior по определению estimator, не fake rows.
Будущий unseen outcome не удаляется из actual книги/следующего fit;
его нулевая predictive mass сейчас — риск empirical model.

RETURN θ_ic — ровно110 M2 hierarchical mean Yticks, на SAME IDs:
m0=ΣYticks/N; mc=(S_c+λm0)/(N_c+λ);
θ_ic=(S_ic+λmc)/(N_ic+λ). Не добавлять RF/fee второй раз.
Фиксированное расписание C109: Jan1 и единственный cold-only Jul1,
strict label_end<соответствующий immutable snapshot cutoff. JanVALID
frozen год, July refit запрещён. Только чистый Jan N<1000 даёт
COLD_NO_ENTRY до единственного Jul1 snapshot; JulVALID frozen до конца
года, JulCOLD — no-entry без новых retry/per-event добора. Selected
defined bad=>ERROR до support, не cold/rescue. SAME schedule/support/
cutoffs у кандидата И обоих matched controls; minimum1000 неизменен.
Это prior-informed engineering default из109, НЕ alpha/новый источник;
prospective отличие от110 cold-B0, не исправление110. No-fit не обходит
RETURN ради покрытия; новый snapshot не переписывает прежний cutoff.
Generic year API caller years/None>=2015, включая fake2022; bounded R
только2015–21, reader end30.12.2021. Fresh actual2015, actual2014=0.

### Строго прошлое actual состояние и правило entry

На signal date d: a_i=Σ_{financial dates<d}1[e_actual>0],
w_i=Σ_{dates<d}1[e_actual>0 AND n_actual>0]. Никакого текущего
частично закрытого дня, paper2014 seed или annual reset actual totals.
r_i=w_i/a_i при a_i>0, иначе0. Goal p берётся из прежнего goal CSV:
S5=289/500, S6=307/500; τ_i=min(r_i,p), не подобранный порог.

J_i=Σ_(w,a) Pic(w,a)*(w−τ_i*a)/(a_i+a).
При a_i=a=0 член определён0 (тогда w=0); никакого epsilon.
Принять первый допустимый source iff VALID AND θ_ic>150000 AND J_i>0.
Строгие сравнения рациональны. Никаких обязательных сделок/квот;
RETURN и все source/common guards обязательны даже при a_i=0.

При 0<=r_i<=p эта формула равна изменению expected finite-prefix ratio
под ВЫУЧЕННЫМ распределением, ЕСЛИ campaign financial-day sets не
пересекаются и isolated teacher имеет тот же whole entryday context.
Это точное алгебраическое равенство, НЕ доказательство истинной
условной вероятности/улучшения долгосрочного primary mean17.
При r_i>p J — сознательный goal-centered surrogate, НЕ exact ratio gain:
иначе r_i=1 запрещал бы любую неидеальную новую кампанию навсегда.
Сохранять также D_i=E[(w_i+W)/(a_i+A)]−r_i как diagnostic, не veto.
Для inactive a_i=0 возможен вклад из0, но positive RETURN обязателен.

Критическое доказательство: prior exit-date<new entry-date означает,
что actual entryday не содержит прежних fees/DPS/exposure кампании.
Prepared context/GLOBALK не reset; full actual campaign days должны
совпасть с isolated paper. Само dates<d в a_i,w_i НЕ достаточно:
если old exit в d дал−.004, новый isolated paper в d дал+.003,
actual day−.001 не выигрышный, хотя новый paper имеет w_d=1.
Если no-reentry/full-day equivalence не доказаны на всех gaps/cap,
NO_GO карточке/коду; не называть score exact и не суммировать paper W/A.
Предиктор не условен по всей эндогенной actual history: calibration,
selection feedback и разреженность бумаги остаются рисками.

## 5. Конечный бюджет и проверки до любого R

Только2 scientific candidates (S5/S6), не3×2. В первой зафиксированной
волне отдельно2 RETURN-only matched ablations (J отключён),2 B0matched
(learned predicates отключены) и2 legacy callbacks с4fixedviews каждый:
итого8 callbacks/14 books. SAME source/common/current readiness,
Jan1/cold-only Jul1 eligibility и COLD_NO_ENTRY во всех трёх policies;
никакого favorable extra trading в B0 на cold годе. Эти4 diagnostics
не резервные scientific кандидаты, их не выбирать победителем после R.
Primary benchmark остаётся прежний normalized CUT fullraw legacy view;
matched controls — дополнительные comparisons, не замена ворот.

Соседи ТОЛЬКО inherited λ50/200 для выживших scientific candidates;
same paper moments можно reuse с exact-ID alias, actual policies/books
учитывать отдельно. Return margin/cells/goal/holding не подбирать.
Дальнейшие mandatory random/transfer/mechanism checks и порядок
первичных отказов FINAL110 наследуются, не отменяются diagnostics.

Аналитический, НЕ измеренный N: прежняя loose bound <=36000 papers
на стратегию/весь bounded pool. Каждый paper обновляет3 histogram
counts и3 RETURN sums. Четыре cells×17 и pooled/cell buckets =73;
число состояний не ограничивать18 или малым Amax. До28 central snapshot
requests (2стратегии×7лет×[Jan1+единственный cold-only Jul1]); JanVALID
не создаёт July request. Каждый fixedλ50/200 neighbour имеет тот же
верхний предел28 requests для двух стратегий; максимум84 суммарно
для centre+двух соседей, только если обе стратегии прошли survivor gates.
Matched policies используют same snapshot-ID aliases, не новые fits.
Sparse support<=eligible N. Для exact scoring допустимо
группировать по A: Q_a=Σ_w P(w,a), M_a=Σ_w wP(w,a),
J=Σ_a(M_a−τ*a*Q_a)/(a_i+a). Это тождество, не truncation.
Calendar upper bound разных A <=8*366 в2014–21, не policy Amax;
CPU/память заранее не обещаны. Synthetic feasibility обязана включать
много разных A/большие exact denominators без clipping/float shortcut.

До R: fresh semantic review именно этого конечного выбора; prereg
точных2 IDs/8callbacks14views/порогов/соседей/источников/goal hashes;
полная synthetic own teacher+histogram+RETURN+executor+book/W5,
actual mutants U-only/ratio-of-means/active-onlymean17/samedayreentry/
currentdaystate/futurelabel/badcoldfallback/goalclip/fee/RF doublecount;
prefix future-corruption, missing/gaps/weekend/cap/zero active net,
generic2022, identical Jan1/Jul1 cold controls; JanVALID noJuly,
JanCOLD→JulVALID/JulCOLD, selected-defined-bad ERROR не rescue,
strict cutoff equality exclusion/immutable snapshots/no third retry;
durable START/error/immutable outputs.
Независимый checker не переиспользует author signals/fit/teacher/book.
Save all paper days/IDs/histogram snapshots/exact rational J,D/actual
closed-date state/reject reasons; arbitrary ints lossless serialization.
Структурный support gate до дорогого R: если при неизменном cutoff
первый actual год неизбежно полностью COLD ПОСЛЕ обоих разрешённых
Jan1/Jul1 snapshot opportunities, annual Sharpe0 означает
автоматический primaryFAIL, как риск C108. Не менять1000/расписание,
не делать бессмысленный полный RUN/выдавать структурный отказ за деньги.

Все прежние основные цели/6metrics+years/мера/DD/W5/return correlations,
second-part/neighbour/transfer gates остаются без ослабления.
No-entry год не скрывать из Sharpe/дней. Runtime/числа результатов здесь
НЕ получены; улучшение RETURN/Sharpe/DD не обещано. R/V/implementation
не разрешены этим листом; следующая стадия — только fresh review.

## 6. Полнота

Четыре прохода: (1) единицы/календарь/teacher и ratio контрпримеры;
(2) strict past/whole-entryday/no-reentry/cold controls;
(3) новизна/повторы/ровно один конечный experiment и конечный бюджет;
(4) независимость/сохранение ошибок/sparse tails/все прежние ворота.
Закрыто4/4 design gates. Эмпирическая пригодность/реализация НЕ закрыты.
