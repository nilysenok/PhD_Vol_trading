# GATES — план девяти конфигураций (линия 2, SV + SV-доп), 03.12.2026

Рабочий каталог: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v`. P = `docs/plany/2026-12-03_plan_9_konfiguracij.md`, S = `docs/plany/scripts/sverka_plan9.py`. Все CHECK запускаются из корня копии. EVIDENCE снят 03.12 ~08:00 по часам Мака.

## G1 — в плане все разделы (1–11)
CHECK: `grep -c "^## " docs/plany/2026-12-03_plan_9_konfiguracij.md`
EXPECT: `11`
EVIDENCE: `11`

## G2 — итоговая таблица Ж-341: ровно 9 строк конфигураций
CHECK: `awk '/^## 10\./,/^## 11\./' docs/plany/2026-12-03_plan_9_konfiguracij.md | grep -cE "^\| (HAR-J|XGBoost|LightGBM) h(1|5|22) \|"`
EXPECT: `9`
EVIDENCE: `9`

## G3 — каждое число итоговой таблицы сверено с первичным файлом
CHECK: `python3 -I docs/plany/scripts/sverka_plan9.py; echo rc=$?`
EXPECT: последняя строка `проверок чисел таблицы: 121; расхождений: 0`, `rc=0`
EVIDENCE: `проверок чисел таблицы: 121; расхождений: 0`, `rc=0`; плюс 10 фактов раздела 2, база N в 3 карточках, арифметика объёма — все OK; живой N печатается справочно: 40140 (пар 3459 + prior 36681), не сверяется (класс № 178)

## G4 — самопроверка скрипта ловит подмены
CHECK: `python3 -I docs/plany/scripts/sverka_plan9.py --self-test | grep -c "поймана подмена"; python3 -I docs/plany/scripts/sverka_plan9.py --self-test >/dev/null; echo rc=$?`
EXPECT: `10` (6 подмен таблицы и базы N + 4 подмены D4), `rc=0` (при непойманной подмене rc = 1)
EVIDENCE: `10`, `rc=0`

## G5 — независимая подмена (не та, что в --self-test) ловится функцией check
CHECK: `python3 -I -c "import importlib.util as u;s=u.spec_from_file_location('sv','docs/plany/scripts/sverka_plan9.py');m=u.module_from_spec(s);s.loader.exec_module(m);t=m.PLAN.read_text(encoding='utf-8');E=m.expectations();L=[l for l in t.splitlines() if l.startswith('| XGBoost h5 |')][-1];M=[('0,6239 / 0,6230','0,6239 / 0,6231'),('32,9 / 33,0','33,9 / 33,0'),('UPR8.XG5.I5, КЛ1','UPR8.XG5.I5, КЛ0'),('374,8','347,8')];print('orig',len(m.check(t,E,verbose=False)),'caught',sum(len(m.check(t.replace(L,L.replace(a,b)),E,verbose=False))>0 for a,b in M),'of',len(M))"`
EXPECT: `orig 0 caught 4 of 4`
EVIDENCE: `orig 0 caught 4 of 4`

## G6 — таблица В1/В2/В3 (конфигурация × вариант) покрывает все девять
CHECK: `awk '/^## 3\./,/^## 4\./' docs/plany/2026-12-03_plan_9_konfiguracij.md | grep -cE "^\| (HAR-J|XGBoost|LightGBM)"`
EXPECT: `7` (шесть строк по одной конфигурации + одна строка «HAR-J h22, LightGBM h1, LightGBM h22»)
EVIDENCE: `7`

## G7 — четыре пункта владельца по каждой из девяти
CHECK: `awk '/^## 4\./,/^## 5\./' docs/plany/2026-12-03_plan_9_konfiguracij.md | grep -cE "^\| (HAR-J|XGBoost|LightGBM) h"`
EXPECT: `9` (пункт (г) — сложность — в итоговой таблице, сказано в шапке раздела 4)
EVIDENCE: `9`

## G8 — вопросов класса A не больше трёх, у каждого умолчание
CHECK: `P=docs/plany/2026-12-03_plan_9_konfiguracij.md; awk '/^## 8\./,/^\*\*Умолчания/' $P | grep -cE "^[0-9]\. \*\*"; awk '/^## 8\./,/^\*\*Умолчания/' $P | grep -c "Умолчание:"`
EXPECT: `3`, `3`
EVIDENCE: `3`, `3`

## G9 — задачи 6–9 Ж-343, по строке
CHECK: `awk '/^## 7\./,/^## 8\./' docs/plany/2026-12-03_plan_9_konfiguracij.md | grep -cE "^(6|7|8|9)\. "`
EXPECT: `4`
EVIDENCE: `4`

## G10 — противоречия названы отдельным разделом
CHECK: `awk '/^## 9\./,/^## 10\./' docs/plany/2026-12-03_plan_9_konfiguracij.md | grep -cE "^[0-9]\. \*\*"`
EXPECT: `9`
EVIDENCE: `9`

## G11 — отдельные разделы: LightGBM h1, LightGBM h22, HAR-J h22, дивиденды (два варианта), гибрид
CHECK: `P=docs/plany/2026-12-03_plan_9_konfiguracij.md; for s in "LightGBM h1\*\*" "LightGBM h22\.\*\*" "HAR-J h22\*\*" "Дивидендный сигнал\*\*" "Гибрид\.\*\*"; do grep -c "^\*\*$s" $P; done | paste -sd' ' -; grep -c "^| | Б — отдельной таблицей (сейчас) | А — во всех девяти на равных |" $P`
EXPECT: `1 1 1 1 1`, `1`
EVIDENCE: `1 1 1 1 1`, `1`

## G12 — объём: сумма новых пар и обучений по четырём лестницам
CHECK: `python3 -I docs/plany/scripts/sverka_plan9.py | grep "объём"`
EXPECT: `OK  объём: [12, 13, 14, 15] → сумма 54, итого 54, N 40 194` и `OK  объём: обучения бустинга [152, 102] + 12 = 266` (после D4: HJ5 5 + 8, LG5 15; до D4 было [12, 5, 14, 14] → 45, N 40 185)
EVIDENCE: обе строки выведены дословно, как в EXPECT

## G13 — длина основного текста (без строк таблиц)
CHECK: `grep -v "^|" docs/plany/2026-12-03_plan_9_konfiguracij.md | wc -w`
EXPECT: ≤ 2500 слов (≈ 4 страницы)
EVIDENCE: `2466` (после D4; до D4 — 2225)

## G14 — РУЧНОЙ: расчётов нет, записаны только три разрешённых файла
CHECK: ручной — командой не выражается (нужен журнал собственных действий агента). Основание: в этой работе не запускались модели, pytest, git; `data/`, `fwd`, `OTL` не открывались; столбцы «2026» не использовались. Записи инструментом Write — только P, S и этот файл; скрипт S открывает файлы только на чтение (`grep -n "open(\|write" docs/plany/scripts/sverka_plan9.py` — записи нет).
EXPECT: записаны только P, S, `docs/plany/GATES_PLAN9.md`
EVIDENCE: ручная проверка агентом: Write вызывался для трёх путей; одна попытка запуска с heredoc отклонена хуком (не исполнена, файлов не создала); временных файлов в репозитории нет (вывод самопроверки шёл в `/tmp/sv9_self.txt`)

## G15 — D4: единое определение В2 (раздел 3 и вопрос 1), строки `upr8/spec.py` сверены с файлом, запас XGBoost h5 при В1 из записанного минимума КЛ0, K1E1 и точная LightGBM h5 с определениями и источниками
CHECK: `python3 -I docs/plany/scripts/sverka_plan9.py | grep "D4"; grep -c "14,0–19,4" docs/plany/2026-12-03_plan_9_konfiguracij.md`
EXPECT: шесть строк `OK  D4: …` (строки spec.py 24–27 и 35/36/39/41; раздел 3 — база клетки без (42); вопрос 1; запас `14,0–19,9 %`, full 0,7450; K1E1 5 и 4; LightGBM h5 2208 и ≈ 1974), затем `0` вхождений старой границы
EVIDENCE: шесть строк `OK  D4:` (в т. ч. `запас XGBoost h5 при В1 = 14,0–19,9 % (нижняя граница full 0,7450 — записанный минимум КЛ0)`, `K1E1: названы оба числа (5 и 4) с источниками`, `точная LightGBM h5: названы 2208 (SLOZHNOST_V2.csv) и ≈ 1974 (S4_FULL.md)`); `0`. Строки поручения 23–24: по файлу в 23 стоит `DEV_YEARS`, пороги — 24–27, взяты по файлу

## G16 — D4: объём плана согласован с четырьмя карточками
CHECK: `awk '/^## 6\./,/^## 7\./' docs/plany/2026-12-03_plan_9_konfiguracij.md | grep -E "^\| (HJ1|HJ5|XG5|LG5|Итого) "`; `python3 -I docs/plany/lestnicy/LG5/scripts/check_lg5.py counts | grep "новых id"`; `python3 -I docs/plany/lestnicy/XG5/scripts/check_xg5.py --n`; `python3 -I docs/plany/lestnicy/HJ5/scripts/check_hj5.py ladder | grep k0`
EXPECT: HJ1 12, HJ5 ≤ 13, XG5 14, LG5 15, Итого ≤ 54 → N ≤ 40 194; LG5 `новых id 15 = 2×6 + 3`, N 40140 -> 40155; XG5 `N 3459 36681 40140 -> 40154 (новых 14 …)`; HJ5 `вариантов без калибровки (k0, D4): 8`
EVIDENCE: совпало во всех четырёх (HJ1 12 id — `check_doc.py`; HJ5 5 + 8 = 13; XG5 14; LG5 15; сумма 54), закрыт

Реестр: закрыто 16 из 16 (G14 — ручной гейт; G15, G16 — D4).
