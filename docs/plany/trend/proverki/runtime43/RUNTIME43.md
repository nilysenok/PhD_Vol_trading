# Frozen future isolated run43 — ТРИ отдельных процесса и разрешения

Source43 immutable: implementation.patch e98021cbf672bf2154f6309dfcbf9dbd6b1c37adf4eff505407061fd0d2c9739.
Card cbfd17598/SHA564e2eea59aee8266c121a52a558249520540b61ad1ef47a00a22805077d07eb.
Новых исходников научных моделей/порогов/путей данных нет. Используются
проверенные12 source43 поверх ROOT42. Автор не импортировал runner и не
запускал новые43 модели: пока только AST/source-only подготовка.

## Units acceptance и отдельный stage GO

Механический pre-count выполнен родителем, mechanical_checks_passed=true,
models_executed=0. Он не разрешает моделей. Root условно принимает старую
денежную книгу/ставку и известный IRAO jump только при соблюдении GLOBAL17
quote-presence и W ПОДРЯД valid интервалов. H1 jump .0071→.79 существует:
никакое исправление H1×100 не доказано/не применяется. Между концами18
missing global days, поэтому целый общий интервал unknown и ломает W-окно.
Это не новая сертификация поставщика. Source43 не меняется.

До smoke родитель архивирует unit evidence/акт и коммитит. Затем создаёт
stage-specific acceptance JSON (автор не фабрикует этот файл):
accepted_old_unit_contract=true; authorized_stage='smoke'
(позже отдельно 'controls'/'run24'); authorized_by;
precount_result_sha256; source43_patch_sha256; evidence_path/evidence_sha256.
CLI дополнительно требует точный acceptance SHA. Missing/false/mismatched
units acceptance/evidence или другой stage — отказ ДО imports/рыночного IO.
Acceptance фиксирует уже принятое units решение4bc3ee561, а НЕ model GO.
model43_go=true автор не фабрикует: отдельное разрешение модели — явная
CLI --go --smoke-only, исполняемая parent после review.
Механический PASS не преобразуется в GO автоматически. Default без --go
только PLAN ONLY. Наличие успешного smoke тоже не даёт разрешения controls.

## Единственная первая команда, пока НЕ выполнять

python3 /tmp/trend43_runtime/runner.py --go --smoke-only --manifest-sha MANIFEST_SHA --unit-acceptance PARENT_SMOKE_ACCEPTANCE_PATH --unit-acceptance-sha ACCEPTANCE_SHA

Результаты только /tmp/trend43_smoke/; каталог должен отсутствовать.
Создание exclusive, run.log/prelaunch.json/terminal_state.json не переписываются.
First exception сохраняет traceback и выходит ненулевым; blind retry нет.
Smoke-only никогда не входит в ветки controls/run24 и не дописывает реестр.
Копия исходного registry —2529 строк, новые попытки в реестре0.

## Smoke-only

Все frozen source43/ROOT sources/tests/card/registry/gate проверяются до/после.
CurrentROOT2529, currentgate122, historicalCAP43=121; никакого ROOT writer.
Audit hook разрешает записи только в выбранный stage-dir, bytecode выключен.
Arrow читает только штатныеH1/IMOEX/effective-rate, каждый DNF имеет train
upper bound≤30.12.2021 ДО IO. Invalid datetime/NaT/timezone/nanos truncation
и неизвестный путь — отказ. Gates/heldout/2022+ полностью запрещены.
Бинарные old train-controls используются только в дальнейших стадиях.
Все три bounded market frame SHA совпадают с принятым pre-count. Input stat
для parquet/свода/corporate size/mtime/ctime/inode/dev совпадают до/после.

Строится полный raw17/cashbook и ОДИН global17 rawclose+netD reference.
Затем торговый smoke по ОДНОЙ бумаге для всех12dv-точек. Global reference
присоединён ТЕМ ЖЕ объектом: shape=(общий календарь,17), не mean1. Оба
исполнения close/next: P/G finite, максимальная сумма весов≤1. Исходные
OHLC/rate fingerprints сохраняются. Никаких шести control P&L, full17
новых43 моделей, sidecar24, append24 или открытия ворот. После smoke STOP.
Результат /tmp/trend43_smoke/result.json; terminal_state.json содержит stage,
completed, frozen_before_after_exact и pin runtime-manifest.

## Отложенные controls-only и run24 — только ДАЛЬНЕЙШИЕ root GO

controls-only требует другой parent acceptance с authorized_stage='controls'
и exact SHA успешного smoke terminal_state.json. Новый процесс/каталог
/tmp/trend43_controls/, новый полный17 reference от тех же pinned inputs.
Считаются ТОЛЬКО шесть прежних объявленных train-контролей:
S4x dv/raw, S3h dv, wpa252 dv/raw, G8C02 wpa504p50 dv.
Все close/next P/G/C/E/M/scale exact против сохранённых train-series.
Новые43 точки не считаются; append0. После controls STOP.
Отдельного actual exd-контроля не добавляем: exd cold/public проверен в
synthetic43; это согласованное ограничение, не выдуманный saved artifact.

run24 требует ТРЕТИЙ parent acceptance с authorized_stage='run24' и exact
SHA успешного controls terminal_state.json. Новый процесс/каталог
/tmp/trend43_run/. Счёт12dv+12raw и один append24 к immutable2529 prefix
SHAeb08972f86fd68caab2544a6654b912c01d177b850f63e0911e4994628f73175 →2553.
Сохраняются24 dailyseries, vol_krug43.json, selection43.csv (orig17/calendar,
legacy поля прежние), control43.json, CEL_KRUG43.md. Старые ряды/CSV строки
не переписываются. При сохранении используются кэши уже посчитанных рядов.
Default select43 opened=() — предварительный выбор БЕЗ историческогоУ6;
independent overlap/резерв после счёта отдельно. Savedgate не читаются.
Никаких svod/itog/реальных ворот. Все input/source/root hashes после exact.

Будущие CLI для двух последующих стадий (не разрешения):
--go --controls-only --manifest-sha ... --unit-acceptance ... --unit-acceptance-sha ... --prior-receipt /tmp/trend43_smoke/terminal_state.json --prior-receipt-sha ...
--go --run24 --manifest-sha ... --unit-acceptance ... --unit-acceptance-sha ... --prior-receipt /tmp/trend43_controls/terminal_state.json --prior-receipt-sha ...

Каждый prior receipt обязан completed=true/frozen=true, точно тот же runtime
manifest pin и правильный предыдущий stage. Искусственных receipts/GO нет.

Финальное data-only решение и архив/акты зафиксированы ROOT commit4bc3ee561
до0моделей43; GATES43G1/G2/G8closed3/8. Их точные SHA перечислены в
MANIFEST.final_doc_evidence, отдельно от неизменного source43/пререгистрации.
