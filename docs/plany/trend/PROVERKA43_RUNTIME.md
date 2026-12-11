# Круг43: архив трёх завершённых runtime stages

Архив подтверждает фактическую разработку43, не независимый
допуск кандидата и не достижение цели. На ROOT6004b9ae1 три
стадии исполнялись отдельными процессами после трёх отдельных
разрешений дирижёра. Успех первой не запускал следующую.
При оформлении этого акта никаких моделей/checker/Python не запускали.

```
Стадия    Сессия  Итог   Новых строк
smoke      30588  exit0           0
controls   45772  exit0           0
run24       8896  exit0          24
```

Smoke: одна торговая бумага AFLT, все12 dv-точек, тот же
global17 reference shape=(1909,17), finite P/G и ограничение
весов close/next. Controls: шесть прежних объявленных точек;
для обоих исполнений P/G/C/E/M/scale exact относительно
сохранённых train-контролей. Отдельный actual EXD-контроль
не добавлялся; это сохранённое ограничение, не новый артефакт.

Run24:12dv+12raw, только TMP append2529→2553, исходный prefix
сохранён. ROOT реестр этим актом не меняется. Все три receipts:
completed=true, frozen_before_after_exact=true, один manifest
a9005198… и прежний science patch e98021cb….
Результаты фиксируют source_unchanged и
market_fingerprint_unchanged=true. Reads каждой стадии —
Arrow до2021-12-31, новых данных2022/ворот/heldout не читали.

Run24 result SHA256:
`4712467e0aaaaf57cf9d983d39d2ed194c3200cd504598ab0e771b2ae2767f1a`.
TMP registry2553 SHA256 (сам реестр здесь не переносится):
`7b2d335a46792e3b5036f823840b871f495ef9df17ce32b811f405f8a1429b58`.
24 новых попытки: всего2633 с учётом TMP43 и исторических80;
122 номерных открытия плюс2 прежних просмотра, новых открытий нет.
DSR при N2733 из OTCHET122 относится к состоянию ДО43;
новый DSR здесь не вычислялся и не подставляется.

Предварительный named G43B=ove20q50+dv — вывод автора по
разработке, НЕ независимый допуск и НЕ пропуск к воротам.
Независимый own barsim/overlap/резерв ожидается. Неизвестный
результат2022–2026 для него не вычислялся. Цель остаётся активной.

Полный архив:
[proverki/runtime43/COPY_MANIFEST.json](proverki/runtime43/COPY_MANIFEST.json)
и [побайтная сверка](proverki/runtime43/COPY_VERIFICATION.md):
41 exact copies, 41 cmp exit0, все SHA совпали, включая18
manifest evidence pins. PEREDACHA/ZHURNAL для старых pins взяты
из совпавших git4bc3ee561 blobs, не из поздней рабочей версии.
Список содержит исходный путь, archive path и полный SHA каждого файла.

Независимый static review был до реальных стадий:8/8 STATIC PASS,
не runtime и не закрытие всех GATES43. Собственный повтор дирижёра —
[check_static_parent.log](proverki/runtime43/review/check_static_parent.log),
exit0; его прежняя команда:

```sh
python3 \
  /tmp/trend43_runtime_review/check_static.py
```

Сохранены exact runtime plan/runner/body/manifest, три acceptance,
review+JSON, checker+parent log и три набора result/receipt/log/reads.
Исторические pending-подписи plan/manifest/review не переписаны
задним числом. Runtime snapshots остаются доказательством с TMP-путями,
не новой CLI-командой и не разрешением запуска.
