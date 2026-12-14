# Д-212. K1–K6, роль author

До кода. Разрешены только разработка и синтетика. Смешанная A
и любые реальные данные закрыты, включая две таблицы и их blob.

G1 CHECK договор 8f3d0929e, схема, границы и обмен с check.
EXPECT два фиксированных git ID, точная проекция B и C, запрет
расширения входов и импорта проектного кода.
G2 CHECK synthetic. EXPECT временные git-объекты, START раньше чтения,
проверка SHA и схемы, журнал SUCCESS, сбои и ERROR без раскрытия,
защита от перезаписи, дубликаты, пробелы, точные типы и ID.
G3 CHECK единственный реальный проход после отдельного GO.
G4 CHECK двусторонняя сверка после обеих SUCCESS, хэши, все поля,
покрытие, неопределённость пропусков, повторы hash.

## Состояние после фиксации

G1 PASS. Карточка 8f3d0929e, SHA256
f71c7ed105e34f13edc79919e3a11b088e7ea94dccb32c369fc3b0d549b71674.
Согласованы с portfolio B первые 12 полей и C девять полей,
включая массив строк годовых оценок. Ключи словарей по номеру
CSV. Строки чисел сохранены дословно. Уникальность nomer в тройке
по целому. Лишний ID или стратегия C дают ERROR.
В SUCCESS поля sha256, inputs.B, inputs.C, card, code, utc, status.

G2 PASS. Временный репозиторий с искусственными входами и
подменяющим git replace. Проверены отказы при смене SHA,
дубли, запрет записи поверх, ошибка START до чтения и ошибка
публикации SUCCESS. При ошибке журнала приёмка блокируется,
включая случай сохранённого early.json без пары START/SUCCESS.
Личный CHECK 38 PASS за 0,80 с

```sh
python3 -B -m pytest -p no:cacheprovider tests/diap/test_revision_early_author.py -q
```

SHA256

```text
457bae5a408a29767255bd8604b5f9ee376c940cbadc0aa03a628e2ea03a4b38 revision_early_author.py
d4819e50256ed30a92bc8090fb5428323b6c8c43222c1aca629b3a93f53c1e55 tests/diap/test_revision_early_author.py
```

G3 PENDING. Только после отдельного разрешения из корня проекта

```sh
python3 -B docs/plany/diap/krugi/revision_early_author.py --author
```

G4 PENDING. Обмен после двух SUCCESS. Покрытие неизвестно.
