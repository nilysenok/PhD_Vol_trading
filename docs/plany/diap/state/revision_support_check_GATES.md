# Независимая сторона REVISION_PORTFOLIO_SUPPORT

G1 CHECK API, границы и точный SHA по 8e4d9fa79.
G2 CHECK собственная реализация.
G3 CHECK generated примеры и отрицательные случаи.
G4 CHECK SHA, сохранение и передача.
EVIDENCE pending. Только текст задания и синтетика.

## EVIDENCE после freeze

- G1 PASS. Карточка 8e4d9fa79 SHA256
  83946ad58fcf0c3ca14996345776ee2d34c06a3831210a40a88067f576df8a93.
  CLI без аргументов. Только PASS A, check_02, journal правой стороны
  и собственный manifest. Проекция T из проверенных байтов.
- G2 PASS. До чтения durable START в новом каталоге.
  Строгий ISO, R, 17 разрешённых, исходный порядок, отдельные
  множества по i и дате, контроль 973/844. Все пары дата и бумага
  для кратности от двух включительно, объединение по выбранным датам.
- G3 PASS. Первый набор 24 PASS. После добавления точного случая
  двух покупок на дату и непостоянного состава бумаг итог
  25 PASS за 0,48 с. Проверены пороги 19/20, 4/5, разделение
  стратегий и частей, повреждения входов, ERROR, INTERRUPTED,
  отсутствие замены результата, exact projection в temp parquet.
- G4 PASS. Заморожены SHA256 по порядку файлов
  krugi/revision_support_check.py
  1470047231aee2e0291b6aeba6193c74672a7a0de60b51d8da6b9a42c55f09b2
  и tests/diap/test_revision_support_check.py
  e92f97225dc7b99b6f552aabc61512ee02fe208cd2442924b952a07cea22f461.

CHECK из корня gl3-v-diap
```sh
python3 -m pytest -q tests/diap/test_revision_support_check.py
```

Только generated synthetic. Данные не открывались. CLI не запущен.
Нужны root CHECK, фиксация и отдельное решение до настоящего вызова.
Вывод о необходимом условии возможен лишь после двух SUCCESS и сверки.
