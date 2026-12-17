# Canonical forward origin / delivery audit: read whitelist

17.12.2026. Только metadata/code, без final numerical admission.
Цель — проверить доставку canonical closed exports на ранее определённом
утреннем query grid, не вывести новый grid из finite target или export presence.

## Этап 1: доказательство независимого query axis, до materialization

Source-only текст: own_lj_production/PASPORT.md, LJ_PRODUCTION_SCHEDULE.md,
models_v2/gl3v/gibrid/own_lj_prod{,_driver,_model,_bank,_state}.py,
own_lj_core.py, screen591.py, bv558.py, pair591.py, krug39_41_core.py,
completion_route_837/LJ_DEPENDENCY.md; подписанные SOURCE_CODE_LOCK и
source_closed_forward/metadata_v2.json, ADAPTER_CONTRACT.json, review.
Проектный код не импортируется. Существующие подписи не пересчитывают модели.

Нужно найти конкретный зарегистрированный provider.origins для full2017–2025
и T2019, его фиксированный universe17 и правило календаря, доступное утром.
Abstract provider.origins API не является concrete calendar/source proof.
Observed S01 date, future tp, finite RV/Y и presence в closed file сами по
себе не доказывают, что query был предписан до утренней выдачи.

Если concrete query-axis proof отсутствует: STOP/UNKNOWN до raw projection;
не создавать заменяющий календарь из realised sessions или target rows.

## Этап 2: только если этап 1 пройден

Raw metadata path из подписанной цепочки S01:
../PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/
matrica_234_period2.parquet. Только schema/date/ticker/session metadata,
projection date/ticker с predicate full[2017-01-01,2026-01-01) либо
T2019[2019-01-01,2020-01-01), без rv/jump/bv/y/feature values.
Никакие raw/module imports, whole-frame load или target-dependent filters.

Closed paths — только 26 exact exports из уже frozen
source_closed_forward/ADAPTER_CONTRACT.json. Только ticker/date,
при T2019 дополнительно rol=test2019; tp не определяет query universe.
SHA opaque и schema — как в прежнем metadata audit.

Ожидаемый grid = предписанные утренние origins × фиксированный universe17,
не intersection по наличию Y или closed forecasts. Сравнить каждый export
с ним: expected/missing/extra/duplicate keys. Не удалять missing или
переименовывать их в domain-ineligible после просмотра. Переданный source
version domain допускается лишь как отдельно предзаданный независимый
contract; внутри него missing = EXPECTED_DELIVERY_FAILURE → STOP.

Extensional delivery coverage не доказывает information/HP clock,
положительность/численные f, forecast quality или final admission.
Никакие closed models/scaffolds не меняются; final values/OOS не читаются.
