# Публикационный вердикт NF metadata: PASS с отдельной цепочкой hashes

Независимо проверена публичная редакция frozen153_manifest и 11
статических JSON-копий в source_nfci_pit/public/. Удалены только
case-insensitive поля заголовков Set-Cookie. Никаких значений заголовка
в этот отчёт не включено. Все остальные разобранные JSON-поля, их
порядок в массивах, 153 source keys, body hashes, данные и clock
совпали с локальными оригиналами. Дополнительный производный
ORIGINAL_JSON_AUDIT.json проверен на отсутствие удаляемых заголовков
и зафиксирован отдельным SHA256.

Изначальная подпись partial_snapshot.json не изменена. Исходный raw
manifest имеет SHA256:
22ddf894f6b387b6bc06ae1fd582f49a7a8287d5a477c569c395e62edec78766.
Public manifest имеет новый SHA256:
e4636f28692525a71c398f813b2c7e1fd20a3af659c850cd33d58d56f5df785a.
Связь original→public и только разрешённая операция удаления независимо
подтверждены. Точные hashes sidecar, public JSON и семантического
non-cookie содержимого — publication_validation.json.

На одном production API MetadataArchive с явным manifest_path raw и
public сравнились 619 metadata states: 153 source snapshots на первом
разрешённом origin и прежние 466 native/initial запросов. Совпали уровни,
known, даты, возраст, body hashes и полный typed результат. Недокачанный
2018 по-прежнему IncompleteCollection, model_states по-прежнему
SourceNotAdmitted. Ни область источниковой подписи, ни модельный допуск
публикационной редакцией не расширяются.

## Воспроизводимость без неопубликованных оригиналов

Raw originals, исходный frozen153 и их первоначальные hashes остаются
локально; их cookie headers не коммитятся. Публичный CHECK не требует
raw JSON: он проверяет public SHA, sidecar SHA, все public JSON,
цепочку к исходному SHA в неизменённом partial_snapshot, 153 body SHA,
619 состояний публичного API против подписанного reference snapshot,
отказ на позднем origin и закрытый model gate.

Это проверено также инструментально: чтение любого из 11 локальных
raw JSON запрещалось monkeypatch-обёрткой Path.read_bytes; публичный
CHECK всё равно прошёл. В git достаточно public metadata, sidecar,
исторического partial snapshot и проверенных immutable CSV-тел.
Локальная полная redaction-equivalence проверка остаётся отдельной
исторической аттестацией: без исходных секретных заголовков внешний
читатель не может заново воспроизвести их удаление, но может проверить
все публичные источниковые данные и выданные metadata states.

Production API выбирается явно:
MetadataArchive(manifest_path=.../'public/frozen153_manifest.json').
Область остаётся frozen 153 keys, а не растущий live collector.

CHECK для чистого публичного checkout:
`python3 -m docs.plany.gibrid.source_nfci_pit_review.publication_check --check`
EVIDENCE: public manifest hashes/source lineage/153 keys PASS;
619 public states и закрытые gates PASS; raw JSON не требуется.

Две технические остановки самого проверяющего сохранены в журнале работы:
первый запуск исправил относительный/абсолютный путь; второй обнаружил
дополнительный производный audit JSON без original counterpart. Для него
добавлена отдельная явная проверка, а не молчаливое исключение файлов.
Исходные raw metadata, signed partial snapshot и collector не менялись.
