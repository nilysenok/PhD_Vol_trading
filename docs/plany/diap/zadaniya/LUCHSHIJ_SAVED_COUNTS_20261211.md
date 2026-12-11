# Saved-only refresh N/DSR в пакете лучшей пары

Полнота .claude/rules/polnota.md обязательна; сначала GATES.
Автор c101_design: новый scripts/diap/luchshij_saved_counts.py,
свои authorGATES/verdict. Checker c99_check: отдельные tests
и свои checkerGATES/verdict. Автор тесты не пишет; checker
production не меняет. Root CHECK/commit до фактической записи.

## Проблема и границы

Старый luchshij_c.py --luchshij/--check повторяет R-стратегии.
Он не подходит для обновления только N/DSR по новым CSV.
Нужен узкий artifact-only инструмент; рынки/движок/fit/R/V
не импортировать и не вызывать. Старый generator не менять,
новый инструмент явно владеет только секцией N/DSR/попыток.
Чужих/диссертационных файлов не менять. Источник обновляемых
чисел — срез целиком сохранённого cel/otchet.md с SHA; пакет
cel/luchshij.md читать полностью, исходные bytes архивировать
в новом существующем root-selected OUT только при apply.
Никаких сырых данных/Vставок/инференсов/финансового пересчёта.

## Результат

1. До кода автор определяет точные уникальные anchors всех
   устаревших N/DSR и согласует с checker. Если таблицы/ключи
   не совпали — явный отказ, не угадывание/подмена всех чисел.
2. Сначала plan/verify без записи, затем отдельный apply в
   explicit OUT с исходным пакетом/источником SHA и diff только
   объявленных строк. Прочие bytes/17тикеров/правила/годы/
   устойчивость/метрики старой пары должны сохраниться точно.
3. Source otchet и oldpacket читать как документы. Выбрать
   источники exact claims, не округлять/пересчитывать DSR самому.
   Исходные N могут включать ROOTUPPERBOUND112/73 и genuine
   callbacks; это snapshot, не выводить из них новые гипотезы.
4. Повторный check должен проверить apply artifacts и актуальный
   sourceSHA/пакетSHA, не повторять стратегию. Новые строки
   provenance не маскируют отсутствие исходной R/Vустойчивости.
5. Atomic write с no-overwrite архива и hash/conflict guard;
   source changed between plan/apply =>FAIL, rollback не стирать.
6. Тесты: обе пары в 4колонках, отсутствующий/двойной anchor,
   неизвестное поле/цифра внеscope, unchanged byteproof,
   источник изменён, повреждён архив/неполные hashes; failclosed.

Не запускать старый CHECK и не записывать пакет до root GO.
Все тесты только fake documents, никакого рынка.

Created 2026-12-11T04:54:03+03:00
