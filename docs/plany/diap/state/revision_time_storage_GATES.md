# Д-213. T-S6 storage project

До чтения. Только технический проект будущего C131, source/text R-only.
Условия8 callbacks/11 views/187 arrays на роль, ≤1GiB на роль,
1GiB отдельный свободный резерв. Старые readers и PrefixViews не менять.
Никаких архивов, запуска, source edits или коммитов.

1. G1 source API и границы ordinary Parquet/canonical columns — PENDING.
2. G2 воспроизводимая композиция positions/PrefixViews и REF — PENDING.
3. G3 strict disk budget/error reserve/отказ без потери evidence — PENDING.
4. G4 обязательный generated CHECK, source freeze и будущая фиксация — PENDING.

## Результат до кода

После первоначальной постановки автор не завершил запись.
Дирижёр остановил этот этап и составил проект на основе
revision_storage_review.md и фактического API двух writers.
Основная версия 0223a8b3, после независимой проверки уточнены
аварийный слот CoW и изоляция от закрытого дерева.
G1–4 PASS в пределах проектирования по версии SHA256
5bff3932a1a3ef39cf34f4d736e187fbdbf89e049e1abd763413d5af7cf4a5f7.
Независимый вердикт krugi/c131_storage_review.md. Сохранить
форматы, старые readers и полный объём проверяемой информации.
Это не доказательство вместимости и не разрешение на историю.
