# Независимая сверка сохранённого открытия124

Вердикт: PASS для сохранённых доказательств. Цель не достигнута.

Команда: `python3 /tmp/trend124_codex_review/verify.py`.
Фактический результат: PASS 6335 checks, 93 archived files.

Сверены точные SHA всех public-after файлов; source/test pins отчёта
не менялись, before==after. В реестре2577 строк; попыток2657,
номерных открытий124, два исторических просмотра; N126/2783.
При чтении не открывались OHLC/индекс/ставки или новые ворота.
Новые просмотры и модели: 0. ROOT writes: 0.

Post-open proof PASS, errors=[]/review_required=[];
SHA625869dd718e0a06862d7847b4d1cab86b7fb33f92b545d3ec5affe65643b219.
Ownsim child/parent result byte-exact:
a7522b288baa82622fa8c30b83b98aeec589fc90396bc66fcbdf5add643a670a.
Ранее фактически исполненный ownsim имеет maxdiff<=1e-12,
leverage<=1, future/intraday corruption prefix errors0 для S3/S4.
Эта проверка не объявляется новым запуском ownsim.

Лучшее122 сохранено: у S4 прибыльные дни51.80588235294118%<52.2%.
Все шесть показателей обеих стратегий124 повторяют122;
мера0.75501464953797%,7из8. Отчёт не выдаёт legacy active121 за успех.

Старый пакет /tmp/trend124_archive незавершён: TRANSFER.json отсутствует.
Его apply_data.py не надо запускать. Создан новый data-only архив
saved124_evidence.tar с 93 точными файлами включая исходники ownsim и
harness как инертные доказательства; no parquet/market payloads. История
ошибок RED/prepass сохранена как есть; отсутствующие receipts не выдуманы.
Список всех файлов/хешей и public pins — MANIFEST.json.

Рекомендуемая запись ROOT родителем:
1. proverki/opening124/saved124_evidence.tar и MANIFEST.json;
2. exact /tmp/trend124_archive/OTCHET44.md в docs/plany/trend/OTCHET44.md;
3. exact /tmp/trend124_archive/PROVERKA124.md как история проверки плюс
   этот REVIEW.md рядом;
4. GATES44/PEREDACHA/ZHURNAL/CIKLY — append actual124/report closure,
   не переписывая исторические pending стадии как будто их не было;
5. Коммит фактических public124 seven dirty files и новых six saved series.
Не требуется новый public gate124 или повтор полного48-минутного full44.
После commit можно продолжить prereg45; это не подтверждает источники45.
