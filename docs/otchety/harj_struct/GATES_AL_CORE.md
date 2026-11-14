# GATES — лист AL-CORE (Ж-270), копия C.G1–C.G4 из `GATES_AL.md` с EVIDENCE, 14.11.2026 12:01 по `date`

Файлы: `models_v2/s18/al_rule.py`, `al_world.py`, `al_core_chk.py`. Спецификация закоммичена до счёта: b919985e; `al_spec_chk --sha`: ok (34 строки).

## C.G1 — правило К1: вложение и известные ответы
CHECK: `python3 -W ignore -m models_v2.s18.al_core_chk --check-rule`
EXPECT: `--check-rule: ok`, код 0
EVIDENCE: «правило К1: 10 000 G; ничьих 4985; мутантов 5» / `--check-rule: ok`, rc 0 (мутанты AL-M1, M11, M12 ×3 пойманы)

## C.G2 — общий проход: старая процедура = r_walk побитно
CHECK: `python3 -W ignore -m models_v2.s18.al_core_chk --check-nest`
EXPECT: `--check-nest: ok`, код 0
EVIDENCE: `--check-nest: ok`, rc 0, 11 с (AM, AMT, AMP × 3 месяца; AL-M2 пойман)

## C.G3 — мир синтетики
CHECK: `python3 -W ignore -m models_v2.s18.al_core_chk --check-world`
EXPECT: `--check-world: ok`, код 0
EVIDENCE: `--check-world: ok`, rc 0 (g_s mem побитно; int, weak — 0 расхождения; мутанты AL-M3, AL-M7 пойманы)

## C.G4 — PIT общего прохода
CHECK: `python3 -W ignore -m models_v2.s18.al_core_chk --check-pit`
EXPECT: `--check-pit: ok`, код 0
EVIDENCE: `--check-pit: ok`, rc 0 (AL-M6, AL-M14 пойманы)

## Реестр
закрыто 4 из 4; ABANDON: 0; pending: 0. Мутанты внутри `al_core_chk` — подложенные результаты и подмены в памяти; мутанты кода через `AL_MUT_DIR` — у тестировщика.
