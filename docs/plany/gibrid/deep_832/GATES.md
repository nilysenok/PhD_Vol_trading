# Приёмка832 · исправление источникового контракта

1. CHECK: python3 docs/plany/gibrid/deep_830/horizon_repro.py
   EXPECT: архивнаяошибка830воспроизведена,а не трактуетсякаккачество.
   EVIDENCE: horizon_repro.json,TECHNICAL_STOP_HORIZON.md.
2. CHECK: независимыйaudit832sentinelнаLJ1=2,LJ5=3,LJ22=5,B=7.
   EXPECT: f/ratio3D,правильныйсрезвfeature/target/release;old830FAIL.
   EVIDENCE: audit832/. Допрогонов832.
3. CHECK: HEADK835 иcritic832; screen832 проверяетдваimmutableprefixSHA.
   EXPECT: warmup/nuisance830неперегенерированы,датызрелостинеизменны.
   EVIDENCE: карточка/хешиэкрана/независимаяприёмка830prefix.
4. CHECK: support832actualfeaturesпослеисправленногопогоризонтуB/LJ.
   EXPECT:54readiness/6gatesвнезависимойреализации,6/6passed.
   EVIDENCE: early832/gate.csv,review832/support_validation.json.
5. CHECK: train832,independent270/4590certs иисточникanchor_h.
   EXPECT: r=Y_h/LJ_h,строгоmaxv22<cut,feasiblebeta,полныйFW.
   EVIDENCE: training/npz(anchor,y,horizon,origin_block,s,v,cut),review832.
6. CHECK: release832послефиксацииcode/картыиindependenttraining.
   EXPECT: issuedf==canonicalLJ_hнакаждомблоке,810M17строк,покрытиенеизменно.
   EVIDENCE:54issue,ledger,decision,stream.
7. CHECK: independentsource_h/выдачи/метрики/допуск.
   EXPECT: allforecastabs/rel<=1e-11,источникипровереныбезобщегоhelper,
   полныйдопускнигденеобъявляетсяпослучайномуминимуму.
   EVIDENCE: review832finalverdict.

Сейчасгейты2–7ожидаютподтверждения. Старые830810просмотровINVALID
сохраненыисчётчик221144необнуляется. Новых832оценокпоканет.

# Итог приёмки

Все семь гейтов завершены. Независимый аудит подтвердил источники
опор для всех горизонтов, 270 учебных задач и 54 выдачи. Независимая
приёмка подтвердила 4590 личных сертификатов, 385050 новых прогнозов,
810 строк метрик и все 12 решений. Допуск 0 из 12 подтверждён.
Это завершённый отрицательный круг, а не достижение цели Г-006.
Источник: review_832/REVIEW.md, TRAINING.md, issue_validation.json;
аудит: audit832/validation.json. Подробнее — ANALIZ.md.
