# C110 implementation after prereg 778407cf6

Полнота .claude/rules/polnota.md обязательна целиком.
Прочитать CLAUDE и правила данных/проверок/мутаций/статистики.
Сначала свои GATES, четыре прохода. Автор не пишет тесты,
проверяющий не меняет production автора. Коммитит root после CHECK.

## Вход и владение

Единственная политика: kartochki/C110.md406строк; semantic review
krugi/c110_semantic_review.md и state/c110_semantic_GATES.md.
Native oracle/source только scripts/diap/c_signaly.py,c_dvizhok.py,
c_urovni.py,c_urovni_dop.py. Читать можно, менять НЕЛЬЗЯ.
Автор c101_design: новые krugi/c110_*.py кроме independent*,
state/c110_author_GATES.md и свой authorverdict.
Checker c99_check: новые c110_independent*.py, отдельные tests
и свои GATES/verdict/proofs. Author tests не пишет.
API согласовать до реализации. Старые C110s не читать.
Файлы107/108/109/frozen и старые тесты не менять. Для109 идёт
отдельная разработка; reusable immutable helper брать только
после согласования его owner/freeze, sourceSHA потом в proof.
Реальных110 data/labels/actualN/fit/R/V нет и нельзя до ROOT GO.
Generated fake2022 разрешён, будущие реальные рынки запрещены.

## Обязательное соответствие

Source first native ready volume-qualified event/day определяется
и гасит quota ДО окна/A20/Q0/X4/actualposition/model/div/fill.
Потом common admission B0/teacher/actual; при отказе не подменять
source поздним событием. Вне окна event тоже burns day.
Сохранить sourceID/rejectreason/unexecuted labels, не label0.
Native daily ATR14first16, weightedbar volume20, R3_current,
prev close/zone через предыдущую STANDARD дату; не подменять
native A14 подготовленным A20 или объём Q0. Own native формулы
и сравнение с oracle на определённом домене до R обязательны.
Defined corrupt/nonfinite source input ERROR, не warmup/clip.

M1 Y/U whole-paper sameIDs/X4/cutoff, genuine32stagefit,
min1000/leaf100 не снижаются; U activezero=-1, nominal I-mask,
EXCESS margin>.0015 обязателен. M2 exact global/cell/papercell
RETURN shrinkλ100; пустые клетки только prior по estimator,
не fake labels. M3 raw observed postentrydate V/S, first acceptance
и отдельный subsequent positive close, no overshootcascade,
cap/open priority, weekend/gap/v0 и nofuturevolume. Лишь actual
nextopen fill, не S/V или L*; positive entryclose сам не exit.

COLD_B0 только чистый selected support<1000; numerical/definedbad
не спасать, currentNO_FEATURE не backoff. Jan1 fixed snapshots,
никакогоJuly в110, generic2022. Label_end после whole exit-day,
strict cutoff; параметры не выбираются по результатам. B0 UNKNOWN
standalone family, не1734/355, corr<.7, никаких waiver.7/.9.
Все actual x0/1,/17,2014flat,fees/DPS/rates/I/P/ST прежние.

## Доказательства до фактического110

Все knownanswers/mutations в конце FINAL карты; genuine generated
past wholepapers>=1000 -> оба настоящих fit -> nonzeroactions ->
books -> BOTH savedverify/compare, все6центров и14moneyviews.
Mock fit/action/sourceeventgenerator не допускается. Genuine cold
B0 и valid learned modes обоих ролей отдельно; раскрыть actual
mode counts, не выдать cold B0 за learnedalpha. Legacy cashcontrol
fixture не выдавать за независимыйlegacyE. ActualR legacy E shared
signals/trades допустимы только для контролей; new6 own policies.

Главные6+доп9метрик,годы/R1/R2/W5/deviations/measure/gates всех14.
Lossless arbitrary-int/rational strings ДО DataFrame inference:
>2^53/>2^63/longtails, JSONcore vs parquet exact; resealed rounded
float должен FAIL. Candidate unitsfinite{0,1},warm2014zero; контрольные
fractional positions не спутать с candidate. Source-keyed savedraw
feature replay с проверкой SHA/schema, no coherentlyresealed X/bins.
Saved reader не ETL/fit/strategy, один раз проверенные ID-indexes;
paper-ID уникален, paper-day/ledger compound keys проверять,
не repeated full DataFrame.sample_id scans как107.

Callback6+2controls/14views с START до работы, нет hidden pre-run
B0/labelcache. Shared immutable teachers/contexts и IDalias явно
с SHA; source/facts/goal/view/env before/after freeze. Own code и
solver source независимы от author; общие immutable boundaries
раскрыть. Полный proof исполняет CHECK, не просто пишет PASS.
R CLI готов, но actualR только после rootCHECK/sourcecommit/GO;
Vproducer/reader не создавать. До передачи source/test freeze.

Created 2026-12-11T05:49:30+03:00
