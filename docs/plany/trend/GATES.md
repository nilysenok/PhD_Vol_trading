# GATES — трендовые S3/S4, этап 1 (Т-001)

Каталог команд: корень копии `PhD_Vol_trading_gl3v_trend`. EVIDENCE — перезапуск дирижёра 04.12.2026 (время по `date`).

G1 (Л1). Инвентарь: код S3/S4, сетки A и B/C/D, выбранные параметры по годам, файлы прогнозов, горизонт и версия модели для B, C, D.
CHECK: `python3 scripts/trend/inventar_check.py`
EXPECT: `OK` — каждый путь и sha из `docs/plany/trend/INVENTAR.md` существует и совпадает; rc 0
EVIDENCE: 14:44 — `OK`. Оговорка: сверка с таблицами 2.14, 2.15, 2.18–2.25 не сделана — текста диссертации с этими номерами в копиях нет (вопрос владельцу); сетки сверены с `FINAL_GRIDS.txt` и кодом.

G2 (Л2). Метрики подхода A из сохранённых позиций: таблица «показатель, напечатано, воспроизведено, расхождение, причина» для S3 и S4; определение каждого показателя названо.
CHECK: `python3 scripts/trend/metriki.py --check`
EXPECT: `OK`, таблица `docs/plany/trend/METRIKI.md` равна пересборке; rc 0
EVIDENCE: 14:44 — `OK`

G3 (Л2). То же для B, C, D (Шарп) и корреляции S3–S4.
CHECK: `python3 scripts/trend/metriki.py --check`
EXPECT: как G2
EVIDENCE: 14:44 — `OK`

G4 (Л3). Перезапуск кода из сырых данных: позиции A для S3, S4 сверены с сохранёнными; расхождение — по бумагам и годам с причиной.
CHECK: `python3 scripts/trend/perezapusk.py --check`
EXPECT: `OK`, сводка расхождений равна `docs/plany/trend/PEREZAPUSK.md`; rc 0
EVIDENCE: 14:44 — `OK` (A: доля равных 1,0, max |Δ| = 0)

G5 (Л3). То же для B, C, D на исходных прогнозах диссертации.
CHECK: `python3 scripts/trend/perezapusk.py --check`
EXPECT: как G4
EVIDENCE: 14:44 — `OK` (B, D: 1,0; C: 1,0 на общих строках, 5 блоков отсутствуют в сохранённом)

G6 (Л6). Одна команда пересчёта B, C, D: вход — файл прогнозов; на исходных прогнозах даёт результат G5 побитно.
CHECK: `python3 scripts/trend/pereschet.py --prognozy moex_volatility/results/final/strategies/data/vpred_aligned.parquet --check`
EXPECT: `OK`; rc 0
EVIDENCE: 13:56–14:18 — `{'only_a': 0, 'only_b': 0, 'dpos': 0, 'dret': 0, 'n': 147840}`, `OK`. Повтор после Л7б — см. журнал.

G7 (Л6). Тесты пересчёта с мутациями.
CHECK: `python3 -m pytest tests/test_trend_*.py -q`
EXPECT: все пройдены, rc 0
EVIDENCE: 14:44 — `112 passed, 1 skipped in 70.79s` (пропущен полный прогон под `TREND_SLOW=1` — это G6)

G8 (Л5). Разбор эффекта C и D: какие сделки и в какие периоды отсекаются, по годам и бумагам.
CHECK: `python3 scripts/trend/effekt_cd.py --check`
EXPECT: `OK`, таблицы `docs/plany/trend/EFFEKT_CD.md` равны пересборке; rc 0
EVIDENCE: 14:44 — `OK`

G9. Данные с 02.03.2026 не читались ни одним скриптом `scripts/trend/`.
CHECK: `python3 -m pytest tests/test_trend_granica.py -q`
EXPECT: пройден, rc 0
EVIDENCE: 14:44 — в составе 112 passed. Фактически в данных диссертации строк после 03.02.2026 нет.

G10 (П). Независимая проверка каждого результата Л1–Л7.
CHECK: ручной — вердикты в `docs/plany/trend/VERIFY_*.md`
EXPECT: по каждому листу «воспроизведено» либо перечень замечаний, закрытых автором
EVIDENCE: `VERIFY_P1.md` (Л1–Л3), `VERIFY_P2.md` (Л4–Л6), `VERIFY_P3.md` (Л7б) — воспроизведено; замечания закрыты Л7а, Л7б, Л7в; незакрытое названо в отчёте («требует решения»).

G11 (Л4). Цепочка «позиции → напечатанный Шарп» формулой `stage5c`.
CHECK: `python3 scripts/trend/sharpe_pech.py --check`
EXPECT: `OK`; rc 0
EVIDENCE: 14:44 — `OK` (8 ячеек, расхождение с напечатанным +0,001…+0,014; исходный ряд ставки отсутствует)

## Т-002 (04.12.2026): подход A, довести до конца

G12 (Л8, п. 2 и отчёт). Главная таблица A: 13 показателей в пределах ±5 % определениями кода диссертации; определение сделок и доли прибыльных.
CHECK: `python3 scripts/trend/a_itog.py --check`
EXPECT: `OK`; rc 0
EVIDENCE: 17:21 — `OK` (13 из 13; сделок в год 3,971 / 2,771; доля прибыльных дней 51,571 / 52,241; независимо П4, П5)

G13 (Л8, п. 1). Шарп с рядом ставки диссертации, восстановленным из сохранённых рядов: 0,622 / 0,921.
CHECK: `python3 scripts/trend/a_itog.py --check`
EXPECT: `OK`; rc 0
EVIDENCE: 17:21 — `OK` (0,622 / 0,921; независимо П4: 0,6217 / 0,9211) — «потолок»: ряд не из первоисточника

G14 (п. 1, файл владельца). Шарп с файлом `docs/plany/trend/cbr_key_rate.parquet`.
CHECK: `ls docs/plany/trend/cbr_key_rate.parquet && python3 scripts/trend/a_itog.py --stavka docs/plany/trend/cbr_key_rate.parquet --write`
EXPECT: файл есть; Шарп 0,62 / 0,92
EVIDENCE: 17:24 — `No such file or directory`. НЕ ЗАКРЫТ: файл владельца не получен.

G15 (Л8, п. 3, 4; отчёт). Два периода; таблица 17 × 2 с параметрами; Шарп по годам.
CHECK: `python3 scripts/trend/a_itog.py --check`
EXPECT: `OK`; rc 0
EVIDENCE: 17:21 — `OK` (`A_ITOG.md` §4, 5, 6; П5: 34 строки и 136 ячеек параметров без расхождений)

G16 (Л9, п. 5). Справочные перезапуски: год Y в отборе; `do_goda_Y`, `kom_005`, оба; база побитно равна сохранённым позициям.
CHECK: `python3 scripts/trend/a_sprav.py --check`
EXPECT: `OK`; rc 0
EVIDENCE: 17:21 — `OK` (независимо П4, П5)

G17 (п. 6, файл владельца). Сверка таблиц 4.1, 4.3, 4.5 с файлом целей в `../PhD_Vol_trading_gl3v/docs/plany/`.
CHECK: ручной — файл целей и таблица сверки
EXPECT: таблица сверки по трём таблицам
EVIDENCE: 17:24 — файла целей нет (`ls ../PhD_Vol_trading_gl3v/docs/plany/ | grep -c -i -E 'цел|celev'` → 0). НЕ ЗАКРЫТ: файл владельца не получен.

G18 (все листы Т-002). Тесты и неизменность кода диссертации.
CHECK: `python3 -m pytest tests/test_trend_*.py -q; git status --short moex_volatility | wc -l`
EXPECT: зелёный; 0
EVIDENCE: 17:21 — `167 passed, 2 skipped`; 0

G19 (П4, П5). Независимая проверка каждого результата Т-002.
CHECK: ручной — отчёты проверяющих (задания `zadaniya/P4_proverka_A.md`, `P5_proverka_A.md`; сводка — `ZHURNAL.md`, круги 2 и 3)
EXPECT: «воспроизведено» по каждому пункту либо замечания, закрытые автором
EVIDENCE: [продолжение ниже; гейты Т-003 — в конце файла, раздел «Т-003»] П4 — 7 из 7 воспроизведено, 6 замечаний закрыты Л10; П5 — 5 воспроизведено, 1 частично (согласованность документов), 2 мутации из 11 не ловились — закрыто Л11 (два новых теста-мутации, красный/зелёный)

## Т-003 (04–05.12.2026): честный отбор параметров, подход A

G20 (карточка). Правило, мера, планки, остановка и сетка каждого круга записаны и закоммичены до счёта.
CHECK: `git log --format='%h %ci %s' -- docs/plany/trend/CHEST_KARTOCHKA.md` против `started` в `docs/plany/trend/chest/*/manifest.json`
EXPECT: коммит сетки раньше первого счёта круга — для всех семи кругов
EVIDENCE: круг 1 21:58:50 / 22:08:24; 2 22:56:08 / 23:05; 3 23:32:27 / 23:44; 4 00:09:10 / 00:21; 5 00:46:45 / 00:51; 6–7 01:15:42 / 01:40:46 (П6, П7, П8)

G21 (Л12). Движок честного отбора сверен с кодом диссертации.
CHECK: `python3 scripts/trend/chest.py --check`
EXPECT: `OK`; rc 0
EVIDENCE: 02:41 — `OK` (три побитных равенства с `a_sprav/baza`, `do_goda_Y`, `do_goda_Y_kom_005`)

G22 (Л12, п. 3 Т-003). Разбор провала честного варианта: окно и критерий; вся сетка; роль резерва.
CHECK: `python3 scripts/trend/chest.py --check` (пересборка `CHEST_RAZBOR.md`)
EXPECT: `OK`
EVIDENCE: 02:41 — `OK`; выборочно повторено П6

G23 (Л12–Л17, п. 4–5 Т-003). Круги до остановки по правилу; реестр попыток только дополняется.
CHECK: `python3 scripts/trend/chest.py --check; git diff 5da07f8cd -- docs/plany/trend/chest/reestr.csv | grep -c '^-[^-]'`
EXPECT: `OK`; 0
EVIDENCE: 02:41 — `OK`; 0. Семь кругов, 80 попыток; лучшая мера 101,5 % (круг 4); круги 5, 6, 7 без улучшения — остановка. Планки ±20 / ±10 / ±5 % не достигнуты (результат, не незакрытый гейт).

G24 (Л15, Л17, п. 6 Т-003). Устойчивость лучшего: по годам, без каждой бумаги, сдвиг на шаг, бутстрап; DSR; честная половина.
CHECK: `python3 scripts/trend/chest.py --check` (пересборка `CHEST_ITOG.md`)
EXPECT: `OK`
EVIDENCE: 02:41 — `OK`; повторено П7 (N = 56) и П8 (DSR при N = 80)

G25 (все листы Т-003). Тесты и неизменность кода диссертации.
CHECK: `python3 -m pytest tests/test_trend_*.py -q; git status --short moex_volatility | wc -l`
EXPECT: зелёный; 0
EVIDENCE: 02:41 — `249 passed, 4 skipped`; 0

G26 (П6, П7, П8). Независимая проверка каждого круга.
CHECK: ручной — задания `zadaniya/P6_proverka_chest1.md`, `P7_proverka_chest24.md`, `P8_proverka_chest57.md`; сводка — `ZHURNAL.md`
EXPECT: «верно» по каждому пункту либо замечания, закрытые автором
EVIDENCE: П6 — утечки нет, числа круга 1 совпали; П7 — круги 2–4 и итог совпали; П8 — круги 5–7 и остановка подтверждены; замечания внесены («Уточнения», «Уточнения 2», Л18). Справочные расчёты «лаг на бар» и «всегда в длинной позиции» у П8 и Л18 разошлись во втором знаке (разные методы) — записаны оба.

## Т-004 (05.12.2026): цель подхода A при изменённых правилах стратегий

G27 (карточка). Правило, мера, планки и сетка каждого круга записаны и закоммичены до счёта; уточнения — до открытия ворот.
CHECK: `git log --format='%h %ci %s' -- docs/plany/trend/CEL_KARTOCHKA.md` против времён строк `docs/plany/trend/cel/vorota.csv`
EXPECT: коммит сетки раньше счёта круга; коммит уточнений раньше открытия — для семи кругов
EVIDENCE: 15:11:16; 15:41:23; 16:08:32; 16:30:09; 16:55:19; 17:16:08; 17:36:50 — раньше счёта каждого круга; «Уточнения 2» 16:07:10 раньше первого открытия 16:07:13 (П10); остальное — П11–П15

G28 (Л19–Л25). Движок изменённых правил: без заглядывания; разработка не читает бары позже 30.12.2021; якорь к позициям диссертации.
CHECK: `python3 scripts/trend/cel.py --check`
EXPECT: `OK`; rc 0
EVIDENCE: 18:42 — `OK`, «ворота: открытий 17»; опыты с порчей данных — П9–П15, расхождений до даты порчи нет

G29 (Л19–Л25). Круги разработки по списку владельца; реестр только дополняется.
CHECK: `python3 scripts/trend/cel.py --check; python3 -c "import pandas as pd; d=pd.read_csv('docs/plany/trend/cel/reestr.csv'); print(len(d), d.num.is_monotonic_increasing)"`
EXPECT: `OK`; `893 True`
EVIDENCE: 18:42 — `OK`; 893 строки (889 разных конфигураций; 4 дубля круга 7), семь кругов

G30 (ворота). Каждое открытие — после независимой проверки и пропуска, один раз на пару, со счётом.
CHECK: `python3 -c "import pandas as pd; v=pd.read_csv('docs/plany/trend/cel/vorota.csv'); p=pd.read_csv('docs/plany/trend/cel/propuska.csv'); print(len(v), len(p), v[['s3','s4']].duplicated().sum())"`
EXPECT: `17 17 0`
EVIDENCE: 18:45 — `17 17 0`; планка 0 у пар 8, 10, 11, 13; лучшая мера пары 80,0 %. Цель и планки ≤ 50 % … «не хуже цели» не достигнуты — результат, не незакрытый гейт.

G31 (Л26). Пакет по лучшему варианту: правила для раздела 2.3, 17 бумаг, Шарп по годам с январём–февралём 2026, устойчивость, исполнение на следующем баре, комиссия, DSR.
CHECK: `python3 scripts/trend/cel.py --check` (пересборка `CEL_ITOG.md`)
EXPECT: `OK`
EVIDENCE: 18:42 — `OK`; 15 просмотров устойчивости записаны в `cel/ustoj_prosmotry.csv`

G32 (все листы Т-004). Тесты и неизменность кода диссертации.
CHECK: `python3 -m pytest tests/test_trend_*.py -q; git status --short moex_volatility | wc -l`
EXPECT: зелёный; 0
EVIDENCE: 18:42 — `390 passed, 4 skipped`; 0

G33 (П9–П16). Независимая проверка каждого круга, каждого открытия и итога.
CHECK: ручной — задания `zadaniya/P9…P16*.md`; сводка — `ZHURNAL.md`
EXPECT: «можно открывать / верно» по каждому пункту либо замечания, внесённые в карточку и итог
EVIDENCE: П9–П15 — см. журнал; П16 (итог, 18:46–18:55) — все числа итога воспроизведены своим кодом, расхождений нет; семь замечаний об оговорках внесены листом Л27 (19:04)

## Т-005 (06.12.2026): продолжение кругов, ворота — выборка для отбора (круги 8–10)

G34 (карточка). Новый порядок ворот и сетка каждого круга записаны и закоммичены до счёта.
CHECK: `git log --format='%h %ci %s' -- docs/plany/trend/CEL_KARTOCHKA.md | head -5` против времени первой строки круга в `docs/plany/trend/cel/reestr.csv` и строк `cel/vorota.csv`
EXPECT: коммит сетки раньше счёта круга — для кругов 8, 9, 10
EVIDENCE: pending

G35 (Л28–Л30). Движок новых правил: без заглядывания; разработка не читает бары позже 30.12.2021.
CHECK: `python3 scripts/trend/cel.py --check`
EXPECT: `OK`; rc 0
EVIDENCE: pending

G36 (Л28–Л30). Реестр только дополняется.
CHECK: `git diff 6b872b4db -- docs/plany/trend/cel/reestr.csv | grep -c '^-[^-]'`
EXPECT: 0
EVIDENCE: pending

G37 (ворота). Каждое открытие — после независимой проверки и пропуска, один раз на пару.
CHECK: `python3 -c "import pandas as pd; v=pd.read_csv('docs/plany/trend/cel/vorota.csv'); p=pd.read_csv('docs/plany/trend/cel/propuska.csv'); print(len(v)==len(p), v[['s3','s4']].duplicated().sum())"`
EXPECT: `True 0`
EVIDENCE: pending

G38 (все листы Т-005). Тесты и неизменность кода диссертации.
CHECK: `python3 -m pytest tests/test_trend_*.py -q; git status --short moex_volatility | wc -l`
EXPECT: зелёный; 0
EVIDENCE: pending

G39 (П17–П19). Независимая проверка кандидатов каждого круга до открытия.
CHECK: ручной — задания `zadaniya/P17…P19*.md`; сводка — `ZHURNAL.md`
EXPECT: «можно открывать» по каждой открытой паре либо замечания, внесённые в карточку
EVIDENCE: pending

G40 (три числа Т-005). Сводка: попытки и открытия нарастающим итогом, DSR лучшего варианта, доля совпадения знака; таблица не шире 60 знаков.
CHECK: `python3 scripts/trend/cel.py --svod 2>/dev/null | python3 -c "import sys; t=0; m=0
for x in sys.stdin.read().split('\n'):
    if x.startswith('\`\`\`'): t=1-t
    elif t: m=max(m,len(x))
print('OK' if 0<m<=60 else m)"` (уточнён 06.12 16:25: меряются строки таблиц, не поясняющий текст — ↺ в журнале)
EXPECT: `OK`; rc 0
EVIDENCE: pending

G41 (Т-006). Таблицы открытий — в двух периодах рядом (2022 — 03.02.2026 и 2022–2025), январь–февраль 2026 отдельной строкой; шкала «в год» — по календарным годам.
CHECK: `python3 scripts/trend/cel.py --check && python3 -c "import pandas as pd; k=pd.read_csv('docs/plany/trend/cel/vorota_k.csv'); v=pd.read_csv('docs/plany/trend/cel/vorota.csv'); print(sorted(k.period.unique()), k.groupby('period').num.nunique().eq(len(v)).all())"`
EXPECT: `OK`; три периода; `True`
EVIDENCE: pending
