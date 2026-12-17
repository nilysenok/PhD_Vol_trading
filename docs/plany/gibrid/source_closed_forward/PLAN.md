# Forward closed sources: read whitelist до metadata

17.12.2026. Только исполнимый adapter/domain паспорт для закрытых компонент
full2017–2025 и отдельногоtest2019. Не поиск ранних2015/16. Никаких
forecast/target/metric/pvalue payload, actual final forecast/оценки или OOS.
Closed models не обучаются и не переобучаются. Admission этим аудитом
не выдаётся; composition/qualified-F/certificate остаются отдельными gates.

## Сначала документы и код, без импорта проекта

Whitelisted repo-код читается только как текст/AST:
models_v2/gl3v/gibrid/{puti,chtenie,krug36_core,krug36_38_bench,
krug36_38_extended,krug37,krug66_68,krug81_83,paket_g005,
paket_h37_core,krug150_152,paket_personal}.py и producer-файлы,
прямо указанные в их canonical manifests/доказательствах.
Документы: bloki/G-001_2026-12-08.md, bloki/G-002_2026-12-08.md,
PROTOKOL_T2019/SEARCH, ARCHIVE_G004,
BRIDGE800_PRE/CHECK и уже подписанные component source паспорта.
Новые документы/producer paths добавляются в REPORT до их metadata inspection.

Specialized sibling roots только readonly, пути по уже известным запискам:
PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/;
PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/nh/ryady/;
PhD_Vol_trading_gl3v_xgb/docs/plany/xgb/tik/zakrytie/.
Не сканировать OOS2026/стратегии/модели весов и не повторять старые proofs.
Data roots по статическому puti.py: HARJ ITOG2/ryady;
gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady;
gl3v_xgb/data/regen/gl3v/XGBTIK/ryady_x026 и ryady_x032.
Разрешены только canonical full/T2019_{h1,h5,h22} из REPORT,
не POTERI/ZERNA/Y2026/cells/остатки и не произвольные соседние parquet.
Точные canonical filenames сначала выписать из документов/кода, затем
только их schema/footer/opaque hashes и разрешённые metadata columns.

## Whitelist операций и колонок

Разрешены stat, schema имена/типы и footer counts. Row-group statistics
читать только для date/tp/clock/h/ticker/branch/version/anchor-ID metadata;
никогда не извлекать stats для forecast/target/metric полей. Whole opaque
SHA256 допускается без декодирования numeric payload.

Для уже конкретно внесённого в REPORT файла разрешён projection только:
stock/ticker, origin/date, target-date/tp, h/horizon, branch/period,
version/model-ID, anchor-ID/имя, units-ID и явно названные fit/HP time fields.
Дата target — metadata, численный Y — **нет**. Numeric opora/F не anchor-ID.
Фильтры до materialization: origin2017–2025 для full; origin2019 дляT2019.
Если metadata axis и scope не доказаны, STOP projection, не пробовать все
столбцы. Whole-file load без projection запрещён. Metadata-only JSON/CSV
разрешён лишь при заранее известной схеме; sidecars с metrics не читать
целиком. Никаких np.load/estimator pickle/читателей, автоматически грузящих
forecast/target/потери. Все скрипты аудита stdlib/pyarrow, без project imports.

## Проверяемые контракты

1. Canonical full иT2019 exports/version/producer — раздельно дляHAR-J/LG/XGB
   и каждогоh; фактическое path/alias/duplicate различать от новой версии.
2. Origin/target/session axes, universe17, units и forecast-column mapping
   установить из schema+producer, без значений. Не путать h22 point RV
   и future-average, LOGHAR anchor и final tree prediction, k1/non-k1.
3. max_tp_fit<origin и отдельный hyperparameter/early-stop/selection clock.
   Full HP на2022 не переносить в causality claimT2019. Нет clock evidence —
   UNKNOWN/blocker, не inference из размера файла/датыmtime.
4. Positive forward adapter contract — точный metadata join/source-version
   domain; actual numeric validity/forecast admission остаётся закрытым.
   DOMAIN_INELIGIBLE и EXPECTED_DELIVERY_FAILURE различать до read.

Выход REPORT: положительные факты по metadata/code, конкретные открытые
блокеры и ещё не доказанные поля. Ни actual final stream, ни metrics,
ни снятие PENDING из metadata/schema/opaqueSHA не следуют.
