# Передача: saved N/DSR helper

Открыто: root CHECK/commit. Фактический apply не разрешён
и не выполнялся. Закрыто 3 из 4 author-гейтов;
G4 остаётся частично открытым. API принят c99_check.
Независимая fake-синтетика PASS:45тестов; личный
author повтор exit0,45passed за0.24s. Production RED
не найдено, тесты не ослаблялись и author не менялись.

Новый scripts/diap/luchshij_saved_counts.py использует
только stdlib и два saved Markdown документа.
Старый generator, рынки, ставки, модели, движок,
исторические R/V и финансовые формулы не импортирует.
Author не создавал/не менял тесты. Коммита нет.

## Точный scope и mapping

Source целиком: docs/plany/diap/cel/otchet.md.
Packet целиком: docs/plany/diap/cel/luchshij.md.
На момент чтения:521 и513 строк соответственно.
Разрешены только3объявленных byte edits:

1. Единственная inline-строка DSR в разделе S5.
2. Единственная inline-строка DSR в разделе S6.
3. Новая секция перед первым разделом S5; повторный
   plan обновляет только эту маркированную секцию.

Source unique anchor — заголовок «DSR при N попыток
(разр. — разработка, пров. — проверка)», затем точный
header S5кр.8/S6кр.8/S5отб./S6отб. и6строк:
DSR разр.; DSR пров. N откр; DSR пров. N всех;
N разр.=попыток; N откр.+соседи; N попыт.+откр.
Порядок/четыре значения/числовой формат обязательны.
В inline S5/S6 берутся колонки отбора (третья/четвёртая):
DSR разр. + N разр.; DSR пров. N откр + N откр.+соседи.
Вероятности не вычисляются и не округляются.

Секция содержит дословно source8строк DSR и4строки
попыток от «Просмотров вне реестра:», без подсчёта
сумм/гипотез. Есть пояснение snapshot/conservative N
и что метрики/правила/устойчивость не пересчитывались.
Обе пары во всех4колонках видимы явно.

Missing/duplicate anchors, неизвестная строка/поле,
неизвестный контент внутри owned секции =>FAIL.
Двойные JSON keys и неизвестные plan keys =>FAIL.
Изменение любого числа внеscope в предложенном
плане не совпадёт с пересобранным exact plan =>FAIL.

## Byte proof и atomic apply

Plan: exact source/oldpacket/result SHA,3edits с
byte offsets/old/new; SHA+size каждого полного
неизменяемого промежутка и их суммарное число bytes.
Render склеивает исходные промежутки без decode/reflow;
следовательно таблицы17бумаг/годы/метрики/правила
и устойчивость внеscope сохраняются побайтно.
В plan абсолютные пути; JSON plan создаётся без overwrite.

Apply требует token LUCHSHIJ_SAVED_COUNTS_ROOT_GO и
существующий пустой explicit OUT. До изменения target:
exclusive source.md/original.md/result.md/plan.json,
fsync файлов/каталога; packet lock через exclusive file.
Затем повторные live source/oldpacket hash guards,
temp в том же каталоге, fsync, atomic os.replace,
fsync каталога и exclusive completion.json inventory.
Права packet сохраняются. Existing archive не затирается.

Check читает архивы и текущие source/packet SHA;
пересобирает только объявленное текстовое отображение,
сверяет full exact plan/result/byteproof/inventory.
Отсутствующие/повреждённые files/hashes не восстанавливает.
При сбое после replace до completion OUT сохраняется,
check FAIL; автоматического rollback/стирания нет.
Hash guard не блокирует произвольного внешнего writer:
root должен держать документы неизменными во время apply.
Concurrent compliant helper блокируется packet lock.

## Проверено author, только fake

One-off искусственные документы:3edits,
122unchanged bytes, verify/apply/check PASS,
history_calls0; повторный plan idempotent.
Missing row, duplicate title, unknown inline field,
source conflict и corrupt original archive отвергнуты.
Это ручной smoke, не независимая тестовая матрица.
Compile/AST PASS:302строки, maxfunction36.
CLI --help/apply --help/check --help exit0.
Полный fake CLI plan/verify/apply/check также exit0.
Финальный независимый CHECK для повтора root:
`python3 -m pytest tests/diap/test_luchshij_saved_counts.py -q`
Checker получил45PASS0.26s; author45PASS0.24s.
Source helper bytes заморожены для root CHECK/commit.

Helper SHA256:
0d028d895c38c191653129d09296932928f55715b055473d8e72849b55be7d4f
Текущие document SHA (не apply artifacts):
otchet:
6d3edf71e9c03e6553eee8213459960ef066a95aab80883628a0a661287fbe4a
luchshij:
627b2cc9931ce3a29b0247b8f466b5842334295e0253eabc733497f7b5e9fe16
Actual plan/helper apply не запускался на этих документах.
Новых стратегий/финансовых результатов нет.

## CLI после независимого допуска

```
python3 scripts/diap/luchshij_saved_counts.py plan \
  --source docs/plany/diap/cel/otchet.md \
  --packet docs/plany/diap/cel/luchshij.md \
  --plan NEW_PLAN.json
python3 scripts/diap/luchshij_saved_counts.py verify \
  --plan NEW_PLAN.json
```

После root CHECK/commit и отдельного GO:

```
python3 scripts/diap/luchshij_saved_counts.py apply \
  --plan NEW_PLAN.json --out EXISTING_EMPTY_OUT \
  --parent-go LUCHSHIJ_SAVED_COUNTS_ROOT_GO
python3 scripts/diap/luchshij_saved_counts.py check \
  --out EXISTING_EMPTY_OUT
```

Root выбирает OUT/plan и проверяет diff до apply.
Старый --luchshij/--check не вызывался.
Source107/MAIN/frozen источники не менялись.
