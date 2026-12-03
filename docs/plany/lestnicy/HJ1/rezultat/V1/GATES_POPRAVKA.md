# GATES POPRAVKA — поправки 04.12.2026 по замечаниям независимых проверяющих (HJ1 В1, окно 2026 у HJ1 и XG5)

Рабочий каталог — копия `PhD_Vol_trading_gl3v_lest`, ветка `gl3-v-lestnicy` (не коммитилась). CHECK — из корня копии, `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`. Реестр: «закрыто 8 из 8».
Прежние выходы расчёта В2 не переписаны; исправление — отдельными файлами `POPRAVKA_2026.md` и пересборкой выходов V1 (их владелец — лист В1).

## G1. XG5: поправка записана и воспроизводится из рядов
- CHECK: `python3 -m models_v2.gl3v.lest_xg5.report --popravka-check`
- EXPECT: `popravka-check: ok`
- EVIDENCE: `popravka-check: ok` (М17 full XL6·К1 / K2 / I5·К1: по дате прогноза 0,6228 / 0,6258 / 0,6230, по дате цели 0,6232 / 0,6262 / 0,6234; пар 85, цели 05.01–12.01.2026; ворота 0,9021 и выбор В2 `LAD.XG5.XL6.К1` не меняются)

## G2. XG5: прежняя проверка расчёта зелёная
- CHECK: `python3 -m models_v2.gl3v.lest_xg5.run --check`
- EXPECT: `check: ok`
- EVIDENCE: `check: ok`; `code_sha` расчёта 1ccb7da386e89584 = `MANIFEST.json` (`report.py` в `spec.CODE_FILES` не входит)

## G3. HJ1: поправка записана и воспроизводится; числа таблицы V1 равны числам поправки
- CHECK: `python3 -m models_v2.gl3v.lest_hj1.v1_out --popravka-check`
- EXPECT: `popravka-check: ok`
- EVIDENCE: `popravka-check: ok` (17 пар, дата прогноза 30.12.2025, цель 05.01.2026; К1Е1 по дате прогноза 0,37627, по дате цели 0,37641; E2 0,37738 / 0,37752; ворота 0,4656 и выбор В1 E2 не меняются; сдвиг +0,00013…+0,00019). Сверка с независимой таблицей проверяющего `KORIDOR_HJ1.csv` (только сверка, 13 ступеней, 4 знака, обе колонки): расхождений 0

## G4. HJ1: выходы V1 пересобраны, `--check` зелёный; строка точной версии исправлена
- CHECK: `python3 -m models_v2.gl3v.lest_hj1.v1_out --check`; `tail -2 docs/plany/lestnicy/HJ1/rezultat/V1/TABLICA_VLADELTSU.csv | cut -d, -f2,8-10,11,12`
- EXPECT: `V1: таблица воспроизведена из рядов: ok`; у FINAL — «коэффициенты — раз в год; множитель КЛ1 — ежедневно», 130, 234 и столбцы `kl` = KL1, разных значений 1259 / 2322; у остальных строк КЛ0
- EVIDENCE: `V1: таблица воспроизведена из рядов: ok`; FINAL: `KL1,1259,2322` (1262 и 2325 дат; 4 даты прогрева c = 1); R9, E2, K1E1, DJ — `KL0`. Строка «Исправлено 04.12 по замечанию проверяющего: было → стало» — в `REZULTAT_V1.md`, раздел «Отступления и оговорки»

## G5. Прежние проверки пакета `lest_hj1` и объявление sha
- CHECK: `python3 -m models_v2.gl3v.lest_hj1.run --reg-check; python3 -m models_v2.gl3v.lest_hj1.run --out-check; python3 -m models_v2.gl3v.lest_hj1.run --series-check`; `git diff --stat -- models_v2/gl3v/lest_hj1/calc.py models_v2/gl3v/lest_hj1/b2.py models_v2/gl3v/lest_hj1/reg.py models_v2/gl3v/lest_hj1/spec.py | wc -l`
- EXPECT: `зарегистрировано до счёта, результаты записаны: ok`; `решение пересчитывается из STUPENI.csv: ok`; `ряды в окне: ok`; 0
- EVIDENCE: все три `ok`; `0`. `code_sha` пакета не изменился: `spec.CODE_FILES` = spec, calc, b2, reg — не правились; `v1*.py` в хэш не входят; `S.code_sha()` = 8253e67a3c175761 (как объявлено в `GATES_V1.md` G3 после перехода карточки на раздел 11; в `MANIFEST.json` расчёта остаётся прежний 289ade9d1a2cba57…, ряды не пересчитывались)

## G6. Тесты
- CHECK: `python3 -m pytest -q -p no:cacheprovider tests/test_gl3v_lest_hj1_*.py tests/test_gl3v_lest_xg5_*.py`
- EXPECT: без красных; новые: `test_gl3v_lest_hj1_v1_popravka.py` (11), `test_gl3v_lest_xg5_popravka.py` (9)
- EVIDENCE: `195 passed` (прежние 175 + 20 новых). Мутанты пойманы: КЛ1 как ежегодный (`--check` красный по таблице и тексту; число значений 9 вместо 2322); по дате цели выдано за по дате прогноза (HJ1 и XG5); обрезка по дате цели не работает; граница t⁺ строго меньше; число в файле поправки подменено; достройка расходится с рядом лестницы

## G7. Прежние выходы расчёта В2 не переписаны
- CHECK: `git diff --stat -- docs/plany/lestnicy/HJ1/rezultat/{STUPENI.csv,RESHENIE.csv,REZULTAT.md,GODA_BUMAGI.csv,MANIFEST.json,GATES_R.md} docs/plany/lestnicy/XG5/rezultat/{STUPENI.csv,RESHENIE.csv,REZULTAT.md,GATES_R.md,MANIFEST.json} | wc -l`
- EXPECT: 0
- EVIDENCE: `0` (изменены только `HJ1/rezultat/V1/{REZULTAT_V1.md,TABLICA_VLADELTSU.csv,USTOYCHIVOST.csv}`; новые — оба `POPRAVKA_2026.md`, два файла тестов)

## G8. 2026 не открывалась как выборка; значения RV 2026 не печатаются
- CHECK: `grep -c "2026-01" docs/plany/lestnicy/HJ1/rezultat/POPRAVKA_2026.md docs/plany/lestnicy/XG5/rezultat/POPRAVKA_2026.md`; `grep -rn "data/fwd\|OTL\|test_locked" models_v2/gl3v/lest_hj1/v1.py models_v2/gl3v/lest_hj1/v1_out.py models_v2/gl3v/lest_xg5/report.py | wc -l`
- EXPECT: 0 / 0 (даты — только ДД.ММ.ГГГГ; в файлах итоги метрики и счётчик пар; в XG5 допустимо одно вхождение — цитата фразы `REZULTAT.md` «строки до 2026-01»); 0
- EVIDENCE: `HJ1: 0`, `XG5: 1` (именно эта цитата); `0` вхождений `data/fwd`, `OTL`, `test_locked` в коде; в памяти читаются только 17 значений RV с датой цели 05.01.2026 (HJ1, достройка расчётным кодом) и столбцы date, ticker, tp5 панели (XG5); ряды на диск не записывались

## Отступления
- Сверка с `KORIDOR_HJ1.csv` проверяющего — одноразовая (файл вне репозитория); в тестах — известные ответы и независимый пересчёт по рядам выпуска (К1Е1) и по формуле QLIKE.
- `v1_out --run --rewrite` — новый явный флаг: перезаписываются только три файла V1 (прежние версии в git); без флага запись по-прежнему отказывает.
- В CSV таблицы владельцу добавлены три столбца в конце (`kl`, `kl_mult_values_dev`, `kl_mult_values_full`); порядок прежних столбцов не менялся.
