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
EXPECT: `6`, `rc=0` (при непойманной подмене rc = 1)
EVIDENCE: `6`, `rc=0`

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
EXPECT: `OK  объём: [12, 5, 14, 14] → сумма 45, итого 45, N 40 185` и `OK  объём: обучения бустинга [152, 102] + 12 = 266`
EVIDENCE: обе строки выведены дословно, как в EXPECT

## G13 — длина основного текста (без строк таблиц)
CHECK: `grep -v "^|" docs/plany/2026-12-03_plan_9_konfiguracij.md | wc -w`
EXPECT: ≤ 2500 слов (≈ 4 страницы)
EVIDENCE: `2225`

## G14 — РУЧНОЙ: расчётов нет, записаны только три разрешённых файла
CHECK: ручной — командой не выражается (нужен журнал собственных действий агента). Основание: в этой работе не запускались модели, pytest, git; `data/`, `fwd`, `OTL` не открывались; столбцы «2026» не использовались. Записи инструментом Write — только P, S и этот файл; скрипт S открывает файлы только на чтение (`grep -n "open(\|write" docs/plany/scripts/sverka_plan9.py` — записи нет).
EXPECT: записаны только P, S, `docs/plany/GATES_PLAN9.md`
EVIDENCE: ручная проверка агентом: Write вызывался для трёх путей; одна попытка запуска с heredoc отклонена хуком (не исполнена, файлов не создала); временных файлов в репозитории нет (вывод самопроверки шёл в `/tmp/sv9_self.txt`)

Реестр: закрыто 14 из 14 (G14 — ручной гейт).
