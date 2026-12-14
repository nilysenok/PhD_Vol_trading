# Д-212 independent A02 synthetic CHECK

До кода02; протоколc5fe63ebe. Старый freeze01/code/error не менять.
Новые файлы check02; только source review и synthetic, historical GO нет.

1. G1 source-only причина01: C124 warm events без decisions — CONFIRMED.
2. G2 warm joins C124/C125+, strict route/ticker/source bar/O1 — PASS synthetic.
3. G3 все прежние synthetic и новые RED/negative regressions — PASS68.
4. G4 freeze/SHA/CLI — PASS своей стороны; root CHECK и новый GO отдельно.

G2–4 PASS root. Независимый CHECK 68 PASS, c345cc82e3fd.
Root 224 PASS до запуска, подробности revision_market_root_GATES.
Историческая диагностика по отдельному 69a8a3cf5, сравнение PASS.

Личный CHECK68 PASS, elapsed27.766795792 s, maxrss267812864 bytes.
Before/after source SHA exact; все кодовые SHA frozen01 лично совпали.
Freeze SHA c345cc82e3fdf91172757793d896265d13340abb719730a0c878d60bb6b08362.
Generated publication SHA5a15044d74c1043ef8c7abf930da963424401f3daaa2a64e30310522199c49a4,
109390 bytes. Полностью synthetic fake source envelopes; actual inputs/outputs0.
Изменения только в новыхcheck02 файлах и fixture-копии, frozen01 не менялся.
Реальный проход02 не запускался проверяющим; требуется parent CHECK и отдельный GO.
