# Full48 на HEAD6240: FAILED_PARTIAL, не полный результат

Actual full session74971 контролируемо остановлен: родительский процесс
завершился exit130 после наблюдавшихся20+ отметок F и точного metadata-only
воспроизведения дефекта legacy COPY. Success=false, complete_coverage=false.
Ни полного PASS, ни полного счёта выполненных тестов здесь нет.

## Что фактически сохранилось

Запуск начат с MFacca на HEAD6240d75e02b89da3083d279f6d5bb3eda8344782.
Точные MF/source/approval/collection и весь разрешённый компактный proof
перенесены в FAILED_PARTIAL_FULL48_6240.tar.gz без изменения исходных байтов.
В архиве только metadata/sourceharness/proof, stop receipts, логи,
единственный законченный serial JUnit и C-reproducer. Basetemp/cache,
raw/native data и COPY_CEL не включены. ARCHIVE_CONTENTS.json сопоставляет
все исходные пути с SHA и членами архива; одинаковые байты не дублируются.
Gzip mtime0/пустое filename, tar mtime0/uid0/gid0; повторная сборка совпала.
XML хранится внутри бинарного архива: trailing whitespace не исправлялся.

```
Этап                   Наблюдавшийся факт
Driver parent          exit130, controlled stop
Serial JUnit           23 cases,0fail,0error,1skip
Shard1 JUnit           отсутствует
Shard2 JUnit           отсутствует
Pytest child terminals NOT_OBSERVED
Полная coverage        НЕ подтверждена
```

interrupted.json содержит cleanup snapshot [0,−15,−15]. Он сохранён как
исторический диагностический файл, но не выдан за наблюдавшиеся итоговые
pytest-терминалы: parent aftercheck явно фиксирует NOT_OBSERVED для children.
Это не три успешных завершения и не допустимый полный отчёт.

## Подтверждённая причина и границы вывода

Отдельный readonly metadata-reproducer C (receipt SHA
 ef060b60228f3183e46c16a10708d997b951531db7565072c5a5935071c1bafa)
подтвердил legacy COPY/native-containment: старый тестовый COPY оставляет
нативные пути за пределами нового TMP CEL, и строгий producer guard их
отвергает. Guard не ослабляется. Это подтверждённый воспроизводимый дефект
фикстуры, не новый экономический параметр и не результат отбора стратегии.
Нельзя по неполным progress-логам объявить, что все20+ F имеют одну причину:
полные shard JUnit отсутствуют. Все оставшиеся ветви требуют нового полного
прогона после проверенного исправления COPY.

На момент этой записи private fixture-fix готовится отдельно. Этот FAILED
PARTIAL пакет не удостоверяет ни его PASS, ни нового полного запуска.
Исходные логи, traceback/reproducer, MF и stop receipts не заменены
исправленным кодом и не переименованы в успешный full48.

## Защищённое состояние после остановки

Родительский FAILED_PARTIAL_ACTUAL_AFTERCHECK.json подтвердил21377 SHA
source/proof объектов и4139 dataset STAT после остановки без расхождений;
HEAD6240 и git status clean сохранены. Отдельный родительский known-link
CHECK после остановки — true; e501 по-прежнему не выдаётся за lstat-защиту
этого non-file. Его буквальный target не открывался данной подготовкой.

Финансовые12, native24, реестр2673, попыток2754 и publiccap127 не менялись.
Допущены только прежние A/B; новых public/MAIN расчётов не было, best122
остаётся7/8. Более ранние genuine1/canonical240/primary CHECK0 сохраняются
своими receipts, но не заменяют обязательный завершённый полный набор.

После SOURCE/pure/peer исправления фикстуры необходим свежий complete full48
с полной coverage, точными четырьмя прежними skips, всеми реальными
терминалами и before/after guards. Только затем возможны отдельные canonical
ожидания/пропуск/commit/freeze/public GO. Heldout/B/C/D/диссертация закрыты.
