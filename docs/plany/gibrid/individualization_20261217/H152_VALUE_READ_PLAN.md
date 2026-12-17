# Один bounded DEV2018 value identity audit — пока только подготовка

Purpose: существующие H1522018 forecast и stored RV сопоставить с уже раскрытым native2018 Y/v, без loss/QLIKE/коэффициентов и без нового прогноза. Actual run ещё не выполнялся. Common late-decision-time разрешение/научный comparator scope устанавливаются отдельно; код не объявляет H152 доступной в 09:00.

Input exact allowlist:

- Три `data/regen/gl3v_gibrid/krug_152/H152_P22_full_h{1,5,22}.parquet` с SHA из frozen `h152_metadata2018.EXPECTED` и H152_DEV_AVAILABILITY. Проекция **только ticker,date,tp,H152_P22,rv**. Predicate в Arrow scanner до Python table: `2018-01-01 <= date < tp < 2019-01-01`. w/C/M/D/state/L/K и прочие численные поля не читаются.
- `h152_dev2018_metadata/METADATA.json`, SHA dc9661063d210e8356c83050ac6396815e78a3d17cea9a4f05c6a0ede50e306e. Его три key hashes обязательны для returned table.
- `prospective_841/NATIVE_LINEAGE_IDENTITY.json`, SHA e955d5273c6883a879b110570f361b0e072843164965578e8fd2fdd66b305938. Не запускается lineage snapshot: используется immutable metadata.
- Ровно `civil_provider_dev/data/T2019_2018_{1,5,22}.npz`, SHA соответственно d679d6df291b91ed244d29ce9045c18dbad360f079b063576779e19035f4da17 / 9c71a4c90fdc7cde934d905cae15c3e7affd077163597c94bb981f1c2a3f7320 / f8be7e0cc8fe862f7b765d219d320d210ad3cf920ce3a2bdafbe66cee9136893. Декодируются только names,s,Y,v,h,tag,block,end. Никаких LJ/XP/features/θ/остатков.

Обе metadata identities, lineage paths и все шесть whole-file SHA проверяются до numerical projection/np.load. Defaultdeny до source читателей; exact `--values-root-authorized` только после root commit/review/grant. Exclusive RUN_INTENT сохраняется до проверок; существующий output не перезаписывается. Все три target/unit/grid проверки завершаются до записи bounded numerical CSV.

Identity: h/tag/block/fixed17/end2018; native positive finite Y и mature v внутри2018; точный match keyset, tp и float RV==released nativeY, без scale conversion/tolerance/drop. Неподдержанное совпадение приводит к STOP. Этим подтверждается общая единица/цель, не одинаковый information set или ex-ante calibration/forecast quality. Нулевые/NaN native label cells не переписываются; исходный benchmark positive/mature mask остаётся.

Output `h152_dev2018_values/`: RUN_INTENT.json, 3 CSV с пятью разрешёнными полями, IDENTITY.json (counts/hashes/target+unit result). CURRENT_BYTES_ONLY сохраняется; историческая independent signature не выдумывается. Physical Parquet page byte-isolation **не заявляется**: decoder может читать общую compressed page, но непрошедшие predicate значения не материализуются в Python/экспорт и не используются. Это не требует отдельного owner export при текущем bounded projection policy.

Pure CHECK (actual read0):
`python3 -W error -m docs.plany.gibrid.individualization_20261217.h152_values2018_toy`

PASS: temporary synthetic Parquet, exact five-column projection и 2019 censor, три различных h, strict native target/unit identity, deliberate doubled-unit/target/h/branch/block mutations STOP, missing row STOP, defaultdeny.

Будущий root-owned CLI (сейчас НЕ исполнен):
`python3 -W error -m docs.plany.gibrid.individualization_20261217.h152_values2018 --values-root-authorized`

Никаких моделей, producer imports, backfill, новых параметров/HP/карточек/счётчика. Следующее численное quality-purpose возможно только после identity review и отдельного решения root.
