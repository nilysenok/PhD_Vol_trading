# Д-215. Независимый расчёт инверсий

G1 CHECK закреплённые SHA и область чтения Д-214, A.
G2 CHECK 17 одновременных D,H до d, FIFO, точные ticks и trace.
G3 CHECK строгие сравнения, все 12 серий, отрицательные случаи.
G4 CHECK независимая синтетика, durable journal и SHA freeze.
EVIDENCE pending. До отдельного разрешения только generated fixtures.

## EVIDENCE после freeze

- G1 PASS. Карточка 9f55313b1 SHA256
  c4a31de7ca43aa08c527eb77baa443b49cb9e609bbf6c63d8b04460cf4c1a2d9.
  Сверка цепочки Д-214 journal, terminal и result, прежнего
  comparison и правой A publication. Только проверенные байты
  D.parquet с проекцией и фильтром. Проверки сортировки, календаря,
  наличия ключей Д-214, формы четырёх групп и конечного binary64.
- G2 PASS. Единый снимок по 17 очередям перед каждым начислением.
  Generated trace вручную задан на переходе R1/R2 с полным
  погашением у партнёра, частичным погашением и сбросом между
  книгами. Отдельно проверены FIFO, избыточный плюс, округление
  точной половины, значения 6.5e-12 и 7.5e-12, большие целые.
- G3 PASS. На synthetic проверены равенство общей средней,
  неразличимые в float отношения, различия DEPTH и NEUTRAL,
  12 серий, пороги каждой стороны и дней, отказы при повреждениях.
- G4 PASS. 45 PASS за 1,11 с. Temp parquet полной формы, фильтр,
  all-zero trace, START до чтения, SUCCESS с SHA, ERROR,
  INTERRUPTED и запрет повтора. SHA256 frozen
  krugi/revision_inversion_check.py
  eb96221a76e5db80f58245e7cdcf69b3b34a4fc8256cce5485c3b7ec9260ba34
  и tests/diap/test_revision_inversion_check.py
  7f957abe789a429d6e1be77f320cf69443cd80c96f015174d7e61e3e66f476a6.

CHECK из корня gl3-v-diap
```sh
python3 -m pytest -q tests/diap/test_revision_inversion_check.py
```

Только generated synthetic, реальные данные и журналы не открывались.
CLI не запускался. Нужны root CHECK, фиксация и отдельное решение.
Для вывода нужны два SUCCESS и точное совпадение групп и trace.
