# Unittrace43B — подготовка, выполнение ждёт parent GO

План/код/гейты готовы;4/4 preparation gates закрыты статическим review.
Actual data diagnostic и его фактический verdict остаются pending.
Ни научных импортов, ни Arrow read, ни raw signal job сейчас не было.
Для provenance считаны только SHA уже сохранённого train artifact и
исходников; raw source stat взят из существующего принятого precount JSON.
Предыдущий audit43 сохраняется как историческое доказательство, gate43 HOLD.

Фиксированы ONLY прежний B20q50+dv/IRAO,20переходов,≤.50.
113-строчный trace43_units.py — свой ST40SMA×3/H4+H1DN50 AND-entry/OR-hold,
не портфельный симулятор. Агрегация D10…18/H4blocks4 повторяет прежние
data semantics. Индекс/ставка/softmult не нужны для bool base-state и
quality admission; не создаётся fake replacement rate/index.

У каждой исходной фазы фиксируется одно решение на previous completed
OWN daily close. Для известного полного окна сохраняются20 пар дат,
overlap каждой и факт пересечения известной границы20.01.2015.
Принятые cross-window фазы и inherited-base phase черезграницу разделены.
Inherited перенос при корректном предыдущем окне НЕ объявляется ошибкой
новогоB. GLOBAL17 защитуA и правило F/H44 кB не переносим.

Будущие reads ровно2: rawIRAO H1 с исходного начала до2021 Arrow cutoff;
saved IRAO P/G/C/E ровно на20.01.2015 того же кандидата. Saved значения
буквальные, без нового P&L/контрфакта/метрик/нормализации или новогоtrial.
Raw source stat и pinned science/saved files проверяются до/после.
Output exclusive только TMP; при несовпадении/source drift стоп.

После parent GO команда с текущим MANIFEST SHA из MANIFEST.sha256.txt:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 /tmp/trend43_unittrace/trace43_units.py --go --manifest-sha MANIFEST_SHA > /tmp/trend43_unittrace/run.log 2>&1
```

Это НЕ разрешение исполнения. Ни whole old control, ни новый admission
не объявлены invalid/valid на основании одной metadata. Итоговый
факт принятого crossing окна должен сначала быть получен и разобран.
