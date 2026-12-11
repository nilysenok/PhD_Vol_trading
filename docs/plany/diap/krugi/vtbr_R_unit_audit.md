# VTBR R-only: согласованность price/DPS unit

Итог: **PASS проверенной масштабной согласованности**, не обнаружен
5000-mismatch. Новое умножение/деление DPS на5000 НЕ требуется:
оно повторило бы уже имеющийся input multiplier. Derived action
для этой проверки — identity. Ни raw, ни R22/105/106 не менялись.

Граница вывода: независимо сопоставлен один cached price right mark
и ВСЕ7 R-only VTBR DPS-строк известного CSV,6из них eligible.
Не заявляется построчная проверка всех OHLC или точности всех
дивидендных объявлений. Volume и V/2022+ bars не читались.
Это input-unit audit, не стратегия, PnL или дополнительный model RUN.

## 1. Какой именно выбранный R source проверен

`data/run/diap_s5_1734_R_author_01/inputs.json`:
M10_VTBR predicate timestamp<2021-12-31,selected/recheckSHA:
`663b8fb2b84d430a8d1840cbbf0774f1f02fcd08bbd22b7e0eff469c4c6e8c47`.
Это записанный SHA прежнего bounded decode, не новый raw-file SHA.
Input manifest SHA:
`4befb275024259d4d054cecdf104a7deb93ba82723812513cae09de44ae0704a`.

Alias VTBR ведёт к full future parquet. Он НЕ открывался даже с
predicate. Каталогcache содержит Numba cache; schema-only обход
parquet из base manifest не нашёл cached OHLC/DPS input table.
Применялся именно доступный R-only right-mark metadata, не подмена
запрещённым повторным raw decode. Вопрос всех H/L/O рядов поэтому
остаётся за пределом выполненного узкого point-check.

Правый mark извлечён только как close/timestamp по пути
`result.json/records/base/metrics/right_mark/VTBR`:
30.12.2021 18:40:00,close241.5. Остальные21metadataкопии того же
входа совпадают, но не считаются21 независимым наблюдением.
Никакие Sharpe/доход/годовые результаты не пересчитывались.

## 2. Bounded PRIMARY MOEX2021 price reference

[MOEX ISS daily history, строго одна дата30.12.2021](https://iss.moex.com/iss/history/engines/stock/markets/shares/boards/TQBR/securities/VTBR.json?from=2021-12-30&till=2021-12-30&iss.meta=off&history.columns=TRADEDATE,SECID,CLOSE,LEGALCLOSEPRICE,OPEN,LOW,HIGH&iss.only=history)
полученHTTP200 с CERT_REQUIRED/hostname=True через уже проверенный
combined publicCA bundle, как в vtbr_future_unit_gate.md.
Ответ содержит ровно30.12.2021,VTBR:
LEGALCLOSEPRICE0.0483; CLOSE0.048195;
OPEN0.048425,LOW0.047925,HIGH0.048615.
Ни V, ни более поздняя дата/volume не запрашивались.

Сравнение:241.5=5000*0.0483 точно в Decimal.
Использован официальный LEGALCLOSEPRICE, а НЕ заявлено равенство
с полносессионным CLOSE: они в первичном ответе различаются.
Cached18:40mark соответствует standard close-frame, а не всему
вечернему raw-дню. Point unit —5000 old-share-equivalent,
т.е. post-consolidation new-share-equivalent масштаб цены.
В2021 физическая акция ещё old-unit; речь о retrospective basis
в поставленном наборе, не о существовавшем тогда новом номинале.
Из одного mark не выводится единообразие всего historical OHLC.

Primary response SHA:
`6e5856e205296827b47c4776d84ffa5e96e0f420a50f1bf1bd74645396cea198`.

## 3. DPS source и фактический выбор loader

Known source из input refs — `docs/plany/diap/dividendy_kontr.csv`.
До чтения совпали dev/ino/mtime_ns/size с pinned fd identity
R22 inputs.json. Читались только VTBR строки last_cum_date<2022,
до преобразования чисел более поздних записей. Схема содержит
dps_rub,mnozhitel_ceny,dps_v_cenah,godna_korr.

Runtime snapshot `runtime/scripts/diap/c_dividendy.py:33–44`
использует dps_v_cenah, НЕ dps_rub; сохраняет толькоgodna_korr=1
и last_cum<=konec. Его строки55–68 задают dps/previous-close;
модуль не импортировался/не исполнялся, финансовый код не запускался.

Все7 bounded records имеют multiplier5000 и точное
`dps_v_cenah=5000*dps_rub`:

|last_cum|dps_rub(old)|dps_v_cenah|godna|
|---|---:|---:|---:|
|2015-07-02|0.00117|5.85|1|
|2016-06-30|0.00117|5.85|1|
|2017-05-04|0.00117|5.85|1|
|2018-05-31|0.003454|17.27|1|
|2019-06-20|0.001098|5.49|1|
|2020-10-01|0.000774|3.87|1|
|2021-07-13|0.001382|6.91|0|

Таким образом eligible numerator уже в5000-old-share unit,
той же, что проверенный cached price mark. Применить factor ещё
раз означало бы создать5000ошибку, а не исправить её.
2021строка не зачисляется данным loader: менять godna/дату или
активировать её по этому audit не разрешено и не предлагается.

## 4. Primary issuer<=2021 и предел проверки amount

[ГОСА ВТБ2021, первичная страница решения](https://www.vtb.ru/agm2021/)
полученаHTTP200 c verify-on. В ней две отдельные суммы на одну
обыкновенную акцию номиналом0.01руб:
0.00138273422595461 из прошлой нераспределённой прибыли и
0.0000173965919370917 по итогам2020. Это old-share per-share
объявления ДО консолидации. Не смешивать обыкновенные/pref.
Страница SHA:
`2f0a85d36ed7ed5c57aebac1ec0ecfa3d5f52f170c2262c6ef6c9feb10438318`.

CSV2021 dps_rub0.001382 округлён/не включает обе части, но эта
строка godna0. Этот факт не доказывает ошибку unit; полнота,
округление amount, entitlement/eligibility — отдельный вопрос,
не повод молча активировать строку или менять frozen результаты.
Все суммы2015–2020 первичными решениями здесь не перепроверялись;
PASS относится к factor/loader/unit, не универсальной DPS-accuracy.
Текущие агрегированные dividend pages с выплатами после2021 не
использовались как источник R-сумм; опора — dated AGM2021.

## 5. Same-cash known-answer, без стратегии/PnL

Чистый тест размерности, НЕ доходность на фактической ex-date:
5000 old shares при P_old0.0483 соответствуют1 equivalent-share
при P_basis241.5; денежная стоимость одинакова241.5.
Для old DPS0.00117 соответствующий basis DPS5.85:
5000*0.00117=1*5.85. Это unit example, не утверждение, что
цена30.12.2021 относится к исторической выплате2015.
Ratio-инвариант проверен перекрёстным Decimal равенством:
0.00117*241.5 =5.85*0.0483, то есть D_old/P_old=D_basis/P_basis.
Нет позиций, дивгэпа, total-return, стратегии или PnL расчёта.

## 6. Решение до107R

Для проверенного R input-view не добавлять VTBR DPS/price action:
identity, basis marker уже5000-old-share-equivalent. Не исправлять
только потому, что новая модель держит дольше: factor согласован.
RAW_R22author808 replication и frozen105/106 source неизменны.
Для новых входов нельзя переносить PASS на другую source-version:
нужны совпавшие selectedSHA/схема/basis и полный no-double-adjust.
Полнота OHLC-проверки/precision DPS/volume и futureV unit gate
не объявлены закрытыми. V-аудит требует отдельного законного GO.

Доказательство выбранных данных: canonical UTF8 JSON,sort_keys=True,
ensure_ascii=False,separators=(',',':'),исходныеCSVстроки строками.
Все7 VTBRRrows SHA:
`aca54688480e5c9d2e75a78582c2beadef0d8717f921d896b6ac5a0446a3f7df`.
Eligible6 VTBRRrows SHA:
`25b85b933fb85ab929e0b88d8359e9584572c9f0b98498d4b7c908598cf7b16e`.
Только right-mark close/timestamp canonical SHA:
`22811c21da3f908c2233af7e90915c0707536e9f90b7e9555c348bc8e226766f`.
Cached R-only result.json bytes SHA (прочитан только right-mark):
`d6a8579c9bfe7150c15ed25099fd1fc3121a5be89307064b2d095f970b6f9ef7`.
Recorded selected DPS hash всех бумаг R (inputs,не новый decode):
`b1ab6c3d1206803851931a2edbb161466bd6521f9f3aac5b29af58d85724d496`.
Runtime dividend source SHA:
`4b690af80e01b863d593436a52403d2304107a0c589492d075343116f78d71a7`.
