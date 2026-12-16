# Own-L_J: инженерный dev replay до final route

17.12.2026. Прямое поручение координатора: реализовать собственный raw
replay B/XP/T0/L_J на двух разрешённых dev endpoints. Это техническая
сверка уже известных прогнозов, не новый опыт качества и не 6/6 NFCI.

1. Scope строго full/dev2016 и T2019/dev2018. Нет CLI для иных endpoints.
   Никаких full2017–2025/test2019/OOS/R22, closed components и новых потерь.
2. Raw source — прежний screen591.source с проверенным A558 source SHA.
   Import происходит только после metadata preflight. Canonical835,
   cache621 и recover не входят в numerical input graph.
3. Pure reuse: pair591.query; revisions596.trajectory/repeat601.features;
   queue815/816 для T0; queue819/796 для L_J. Полное расписание и поля
   описаны в ../completion_route_837/LJ_DEV_REPLAY_PLAN.md.
4. 54 dev ключа, 216 выбранных матриц B/XP/T0/L_J. Внутренние teacher
   кварталы дополняют только свою ветвь после issue и s<v<=end;
   eligible дополнительно требует v<cut. Внешние 2016/2018 не дополняют
   ни один training archive в этой сверке.
5. Source/predictor/teacher h строго h1/h5/h22, личные session targets.
   Cold T0=XP, cold L_J=T0, прежние ready/support/defect и fallback.
   Нормировки/артефакты каждого cut из собственных старых строк.
6. READ_AUTH.json изначально read_allowed=false. До actual read нужны
   независимая статическая критика и SOURCE_REVIEW.json scope
   OWN_LJ_DEV_REPLAY_ONLY/read_allowed=true, commit root. Новый код,
   паспорт, locks и auth должны быть byte-equal HEAD. Общие legacy
   guards существующих модулей не меняются и не обходятся.
7. Metadata guard проверяет worktree/branch, commit, код/source-audit
   hash, auth scope, endpoints, запрет metrics/final/oracle-input,
   независимый verdict с точным code-lock SHA/endpoints и отсутствие
   прежних release outputs. Он
   выполняется **до** импорта screen591/core и открытия market data.
8. Первая попытка не перезаписывается. data/*.npz/manifest.json создаются
   через exclusive write. --check воспроизводит и сравнивает без записи;
   unrelated commits не меняют сравниваемый forecast manifest.
9. Export содержит raw/query features, B/XP/T0/L_J, личные Y/v/маски,
   append-only bank с sourceblock и denominator4(XP,O,T0,R)/T0 SHA,
   текущие O/R для teacher audit, solver beta/design/rho, centers/scales, state q/v,
   первоначальное состояние и path, source/code/auth provenance. NPZ
   детерминированный C-order little-endian без object/pickle и wallclock.
10. Синтетика использует искусственные RV, IO-denied pure imports,
    gate-first runtime, физические prefixes, h sentinel2/3/5 через
    actual cold replay, IRAO bad window, strict maturity equality,
    запрет endpoint2019 и детерминированное сохранение/чтение в памяти.
11. Никаких score/evaluate/DM или сравнений качества в primary. Сверка
    signed legacy streams — отдельный oracle layer независимого checker.
    Он проверяет source/key/h/target/mask и каждое значение <=1e-11
    absolute/relative; hashes должны совпасть при прежней арифметике.
12. Только после независимого parity54 и root CHECK решать production
    извлечение чистого графа. Это не открывает final и не заменяет
    квалификацию нового кандидата. Annual production уже описан отдельно.

## Воспроизведение

Без исторических данных, сейчас:

```sh
python3 -W error -m models_v2.gl3v.gibrid.own_lj_dev --self-test
```

До root seal --preflight/--run запрещены READ_AUTH=false и незапечатанным
кодом. Независимый static review пройден; root запечатывает READ_AUTH=true
только для этих dev данных вместе с кодом/locks и verdict:

```sh
python3 -W error -m models_v2.gl3v.gibrid.own_lj_dev --preflight
python3 -W error -m models_v2.gl3v.gibrid.own_lj_dev --run
python3 -W error -m models_v2.gl3v.gibrid.own_lj_dev --check
```

--check тоже читает разрешённый dev source и требует той же авторизации;
это не безопасная команда до source gate. Independent checker/свои
команды задаёт review после согласования полей. Пока actual reads0,
real replay outputs0, new metrics0, final panels0.

Root seal 2026-12-17 01:19 MSK: статический SOURCE_REVIEW связан с точным
code-lock SHA; разрешён только исходный DEV replay без потерь/метрик.
Численное равенство старому конвейеру ещё не установлено.
