# Accepted H152: конкретная доступность DEV benchmark

17.12.2026. Только код, существующие metadata/passports, наличие имён файлов и opaque whole-file SHA. Ни один новый Parquet footer/projection/forecast/target/θ/loss array в этом аудите не декодирован. Далее **план**, не разрешение выполнить extract. Никакого обучения, backfill, вызова старого `--check`/run или закрытого producer.

## Короткое решение

- **2016: H152_P22 UNAVAILABLE в подтверждённом архиве.** Ранняя K14 есть лишь с IV квартала 2015, иной quarterly schedule; отсутствует подтверждённый подходящий LG h5/h22, h1 использовался как early-stop год. Полный H152 graph не воспроизведён. Нельзя поставить LG=HAR-J, M=1,D=0, w=0 или назвать XP/L_J принятой H152.
- **2018: существует accepted H152 full archive** для всех h. Его bounded DEV-only extract возможен без обучения, но пока не выполнен. Это конкретный full-branch benchmark на 2018, **не** отдельный T2019-validation H152 и не обещание чистого раннего отбора. Полный HP/selection clock closed ancestors имеет известные исследовательские ограничения.
- **2018 отдельной T2019-ветви H152: UNAVAILABLE/не подтверждено.** `krug37.inputs:15–17` явно оставляет только test2019 для T2019; H152 наследует этот origin grid. Наличие файла H152_P22_T2019 не доказывает val2018 rows. Известная отдельная K14 val2018 не закрывает LG h22 и state/history graph H152.
- A actual fits не должны получить статус «проверено против H152 на двух внешних годах» при отсутствии 2016. Можно честно зарегистрировать дополнительный описательный 2018 full-H152 comparator и отдельный контроль K14, сохраняя UNAVAILABLE в 2016/отдельной ветви. Это не замена прежнего all6 gate и не автоматический допуск новой final-процедуры.

## Точные accepted артефакты и clocks

Repo-local root `data/regen/gl3v_gibrid/krug_152/`. Наличие файлов проверено filename-only, без открытия payload:

| Имя | Bytes | Opaque SHA256 сейчас |
|---|---:|---|
| H152_P22_full_h1.parquet | 3207186 | cb7bafa0bb54a07bb4eeefe708d4847307b0cec92e6c947eb4336491acb7f0c7 |
| H152_P22_full_h5.parquet | 3147969 | 51885a966784ddca64f35bec6bbae99ce42056ae697621c7603ea81e7bc35cc2 |
| H152_P22_full_h22.parquet | 3152697 | 41cfdd0b8548cea381d5da05a43b4fa67114a0e0640c1ab5eadbacde82074370 |

Эти SHA устанавливают текущую byte identity, не заменяют первоначальную независимую подпись accepted artifact. Если retained historical manifest имеет иные SHA — STOP/разбор storage history, не перезапись. `compact519` относится к n≥519 и указывает эти H152 файлы как anchor; не вызывать его unpack/load всего контейнера для DEV extract.

Минимальная ожидаемая схема из producer `krug150_152.estimates`: ticker,date,tp,rv,f_harj,baseline,baseline_reference,M,L,D,state,w,C,H152_P22. В фактическом schema могут быть дополнительные inherited поля. Типы/наличие ещё надо подтвердить footer-only в зарегистрированном reader; это не уже выполненная schema validation. Ровно H152_P22, не P5/P63; поле B_is существует в формуле как промежуточное, не обязательно столбец B.

`g005_outputs.run` обрабатывает full/T2019/extended раздельно, `g005_outputs`→`krug66_68.read_inputs`→H44_W75. H44 идёт через `krug37.inputs`: K14 и LightGBM non-k1, общая grid intersection с positive RV. Full canonical origin-domain по подписанному `source_closed_forward/metadata_v2.json` начинается 03.01.2017. Самостоятельной H1522016 из этого source graph не получается. Для H152 calibration учёт только личных tp<t (`krug150_152.sums:37–50`), с отдельных накоплений каждого period/h; T2019 состояние с нуля (К153–155). Это не годовой frozen intercept: w/C могут causal-update на matured archive rows в full. Target — RV одной h-й личной сессии после origin, не средняя будущего окна.

У full-H152 нет единственного общего fit-anchor: K14 ежегодный fit, LG имеет horizon/version-specific fit/ES/layers, M/D dated transforms, а H152 w/C — expanding matured online history. Наличие archive не доказывает, что выбранная архитектура/HP была объявлена исторически до 2018; исследовательский post-selection статус сохраняется.

## Компоненты, которые можно сравнивать отдельно

HAR-J base directory: `../PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady/`.
LG base: `../PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady/`.
Для 2018 full берутся только эти шесть исходников (SHA/schema уже существуют в metadata_v2.json; повторного projection не было):

| h | HAR-J файл / SHA256 | LG файл / SHA256 |
|---|---|---|
| 1 | HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h1.parquet / e7d87a9e1ea6c1a48f05763b93d120c39970ef0e8e059142dd2ee6377926afe2 | LGBM_NH_full_h1.parquet / bc27d994ba88d223f9805b434eba203004025ad17f8e81862a1ce956ac966731 |
| 5 | HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h5.parquet / 4918b33c57e222cfc2a4d09d4ce5a90bd39f818f6e043d7c35f60f050426a91e | LGBM_NH_full_h5.parquet / ac2c426c59b3788a0e815dd3ff78de707f3a3db87e2e0cf993c87230561cbfb1 |
| 22 | HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h22.parquet / 99d8bdf53b5104101989d41777a8f401c4160d53354dbfa4abc4329f01aa3b73 | LGBM_NH_full_h22.parquet / e03e2c0c23a8d252aa44a8edf9c53a3205f97984d4018d7b6450e3b26c4e4e95 |

Схема canonical K14: ticker,date,tp,f,rv,step,repl; LG: ticker,date,tp,f,rv,step,versiya (h5 отдельные seed files не нужны). Численная колонка **f — canonical final forecast**; h22 raw-producer field f мог быть HAR-J offset, а F — LG output, поэтому raw-cache не читать и не подменять им canonical f. `puti.lgbm_key(...,bez_signala=True)` обязателен: default h22k1 другой канал, исключён.

Full K14: annual JanY; `pd_dvizhok.bounds/train_mask` ограничивает origin до D−1 год, окно62 месяца; `pit_check` требует target<D. Персональный OLS/filter имеет свой fit anchor. LG full h1: fit target≤Dec(Y−2), ES≤Dec(Y−1), refit≤Dec(Y−1); h5 GF175 имеет двухлетний schedule, h22 F3/MON — P split. Эти code clocks не доказывают HP-as-of timestamp: effective HP/layer selection отдельно UNKNOWN (`source_closed_forward/REPORT.md:92–123`). Нельзя приписать годовой step календарю гиперпараметров.

## Ранняя 2016: что найдено и почему этого недостаточно

Существующий `OPIS.md:213–250`, `BRIDGE800_PRE/CHECK`, `PROTOKOL_T2019_SEARCH`:

- `../PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/opora/OPORA_h{1,5,22}.parquet` существуют filename-only. K14 raw forecast в них с 01.10.2015; признаки `rannij`, t_max,tp_max, quarterly anchors. Это **отдельная ранняя K14**, не accepted annual version и не LG trees. Прежняя опись содержит 2016 rows, новые значения не прочитаны.
- LG `nh/h1/N.dev.*` — 2016 stopping block; не чистая независимая out-of-fold validation того же fitted эксперта. Подходящие h5/h22 ранние archives не подтверждены. Поиск не равен доказательству отсутствия всех возможных копий.
- M, dated DVCA D, собственные состояния, ранние w/C priors и immutable source versions требуются вместе с K/L. Сами bare K142016 values не образуют H152. Старые1053 rows также не допускают native H152 training: R0 не подтвердил их early chain.

**Разрешённого решения через retrain здесь нет и не предлагается.** UNAVAILABLE — свойство найденного квалифицированного архива, не теорема, что прогноз H1522016 математически невозможен. Нельзя считать отсутствие раннего baseline победой кандидата/нулевой loss или исключить 2016 из прежних обязательных целей без новой явной постановки.

## Отдельная val2018 ≠ full2018

K14 `_T2019_h{1,5,22}` содержит rol=val2018 с fit origins2014–2017 и tp≤31.12.2017; schema ticker/date/tp/f/rv/step/repl/rol. В существующем `g006/reserve/run_r2.py:56–77` есть bounded extraction с rol/date/tp predicates и старым hash; **не запускать его**, он также открывает labels/оценивает свой опыт. Это только шаблон точной projection.

LG canonical T2019 h1/h5 имеет val2018, но ES/calibration/family-selection оговорки; canonical non-k1 h22 **не содержит** отдельный готовый val2018 output. `PROTOKOL_T2019_SEARCH.md` различает raw P2018 (fit≤2016) и отдельную OPORA_T2019_h22; это не взаимозаменяемые branches. `source_alternative_anchor_review/VERDICT.md:40–48` отдельно установил HP2022-derived blocker для **конкретного** VAL18_CHLENY h5 cache — не переносить этот вывод на все LG версии, но и не объявлять данный cache qualified.

Поэтому full2018 H152 может служить immutable accepted-full comparator в исследовательском DEV описании, но не закрывает missing T2019-validation baseline, его clean selection или all-branch training support. Две ветви нельзя молча объединить под одним именем baseline.

## Критический issue-clock gap: совпадение date/tp не равно одинаковой задаче

Закрытая K14 имеет доказанный **current-session** input. Sibling `harj_centr/ct_spec.Kl.nov=False`; `ct_dvizhok.design:27–33` вызывает `k3_dvizhok.rv_raw(p,False)` и добавляет `jump` текущей строки. `k3_dvizhok.rv_raw:43–47` вызывает `t1.feat.rv_block(p,"d0")`; `t1/feat.py:18–24,34–39` строит RV дня t и rolling5/22, заканчивающиеся t, shift=0. Это не просто неясный timestamp: **RV_t и J_t — реализованные величины текущей сессии**. Target при этом `common/data.py:_add_targets:67–76` есть `rv.shift(-h)` и `date.shift(-h)` по ticker. K14(t,h) прогнозирует RV сессии j+h после наблюдения текущей j; значения не превращаются в доступные до сессии t от date-only метки.

H152 наследует этот f_harj и L; также M включает RVI108. `krug108_110.daily:28–39` берёт bars текущего дня до 18:30 и current-day lastclose; `calculate:79–85` мапит multiplier по той же date. Значит как минимум K14/RVI inputs не обосновывают выдачу H152 в 09:00 той же civil date. Возможный конкретный cutoff — после поступления всех нужных close/bar inputs; **точный historical EOD timestamp самого H152 ещё не доказан**, не следует автоматически назвать его 18:30 или полуночью. Обнуление веса K14 на части строк не устраняет необходимость общего clock-proof; это не permission на условный просмотр w.

LG h1/h22 producer принимает X и own HAR-J support; exact per-feature lag/availability всех nested inputs в этом аудите **UNKNOWN**. Ни annual fit-anchor, ни max_tp_fit не доказывают morning feature availability. Уже доказанной зависимости K14/RVI достаточно, чтобы запретить автоматическое same-date09 копирование H152; дополнительных LG значений не требуется. DVCA `known`/date и старые правила 18:00 не подтверждают known-before09: source announcement clock должен остаться отдельным условием, без перемещения новости назад.

Новая собственная DEV цепь `pair591.query:128–142` использует `days.searchsorted(axis)` и только raw dates STRICTLY BEFORE запросом s; `own_lj_core` выдаёт XP/T0/L_J до `p.labels`. Её target `pair591.labels` — h-я personal date строго после s. Поэтому при native date t обе задачи могут иметь **одинаковый realised target RV(j+h)**, но различные информационные множества: новый f09 не знает RV_t, закрытый fEOD его использует. Это не честное сравнение одинакового момента выдачи, даже при полном key/target equality и одинаковой размерности M17.

Текстовая authority: `g006/calendar/CONTRACT.md:15–26` определяет новую поправку до баров текущей сессии и разрешает закрытые прогнозы той же даты **при подтверждении происхождения**. Эта условная формулировка не доказывает, что closed current-RV forecast был известен утром; прежняя T0 проверка date/tp/target и array equality не является source-clock доказательством. Сам Г006 §2 требует точное information set и delay. Возникло реальное расхождение development clocks, которое надо явно урегулировать протоколом, сохраняя исходные цели/оценки; оно не снимается численным равенством архивов.

**Запрещённые короткие решения:** не переименовывать EOD(t) в 09(t); не сдвигать его на утро t+1 с прежним h (при native arrival target lead станет h−1 и calendar gaps неоднозначны); не заказывать h+1 extrapolation/retrain; не сдвигать Y или origin mask; не использовать будущий факт current-bar presence для выбора offset. Lagged closed quote может быть отдельным known predictor только в отдельно зарегистрированной head-процедуре с original origin/target/version, не forecast той же цели и не baseline replacement. Это не предложенная к исполнению модель.

Практический статус bounded extract ниже: он может восстановить **описательное сравнение архивных значений на общей realised цели**, но до clock/protocol resolution не становится admissible same-information benchmark для A09. UNAVAILABLE2016 и INFORMATION_CLOCK_MISMATCH2018 — разные blockers; оба надо сохранять. Ни один новый fit здесь не разрешён.

## Минимальный следующий read plan — только после root GO

1. Зарегистрировать один DEV_COMPARATOR_2018_ONLY reader/purpose, exact 3 H152 paths+SHA выше, existing component manifest hashes и fixed17. Не импортировать g005_outputs/chtenie/krug36.load: они читают весь контейнер и/или test2019. Не вызывать H152 producer.
2. До численных колонок: whole opaque SHA; footer **только schema**, без numeric-column statistics; metadata projection ticker/date/tp с predicates `date>=2018-01-01 AND date<2019-01-01 AND tp>date AND tp<2019-01-01`. Validate fixed17/unique keys/typed h from fixed filename. Никаких projected 2019 rows. Initial purpose может остановиться здесь и сохранить только identity/coverage report.
3. Если root отдельно допускает values в том же точном predicate: H152 projection **ticker,date,tp,H152_P22**; K14/LG projection **ticker,date,tp,f,step[,versiya]**. Не читать rv/loss/w/C/M/D/state/coefficients. Join к уже разрешённому immutable DEV2018 target grid; исходный benchmark mask и его Y остаются source of truth. Пропущенные query keys — explicit MISSING_DELIVERY/UNAVAILABLE, не drop/select по future Y.
4. Arrow dataset/scanner должен применять exact row filter **до материализации Python table** и finite column projection. Canonical full files имеют одну row group: storage decoder может физически декодировать страницу f с поздними строками ради selection, хотя они не поступят в результат. Если policy запрещает даже внутреннее page decode закрытого suffix, bounded scanner недостаточен: нужен отдельно выданный owner-prepared DEV-only export либо STOP. Нельзя обещать физическую byte-range изоляцию 2018 для такого Parquet layout.
5. Сохранить исходные source branch/version/h, exact predicate, returned key hash/forecast hash, all selected rows; независимый checker повторяет из frozen input. Никаких текущих моделей/θ/новых HP/forecast generation; сравнение с H152 и остальные metric reads требуют явного следующего quality-purpose, не разрешаются metadata stage.

Практический вывод: конкретный путь **проверить уже существующую H1522018** есть, компоненты не обучаются. Полного сравнения по двум DEV внешним годам и отдельной ветви пока нет. Это явный baseline-bridge blocker, который нельзя закрыть переименованием L_J или недокументированным переносом accepted full history.

## Подготовлен минимальный metadata reader (ещё не actual run)

`h152_metadata2018.py` разрешает только exact CLI `--metadata-root-authorized`; отсутствие флага завершает до PyArrow/source readers. Все три whole-file SHA сверяются **до** первого footer/projection; сохраняется exclusive RUN_INTENT, повтор не перезаписывает попытку. PyArrow scanner материализует только ticker/date/tp под объединённым 2018 origin/target predicate. Schema содержит имена/типы без numeric statistics. Output: keys-only CSV и METADATA.json с fixed17/count/keyhash/sourcehash, `CURRENT_BYTES_ONLY`, clock/quality false и явным отсутствием physical byte-isolation claim.

Pure CHECK (только временные synthetic Parquet, не repo archives):
`python3 -W error -m docs.plany.gibrid.individualization_20261217.h152_metadata2018_toy`. PASS: default deny, три identity доprojection, исключение 2017/2019 origins и targets2019, fixed17, metadata-only output, SHA failure intent и no overwrite.

Будущий root-owned actual CLI после независимого review и commit: `python3 -W error -m docs.plany.gibrid.individualization_20261217.h152_metadata2018 --metadata-root-authorized`. Сейчас **не выполнен**. Нет нового auth JSON/lock/producer/fit/framework.
