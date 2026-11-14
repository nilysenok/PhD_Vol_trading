# GATES — лист AL-SYN (Ж-270), копия Y.G1–Y.G4 из `GATES_AL.md` с EVIDENCE, 14.11.2026 13:16 по `date`

Файлы: `models_v2/s18/al_syn.py`, `al_syn_chk.py`; `docs/otchety/harj_struct/S_AL_SYN.csv`; ключ `S.AL.SYN`. `al_spec_chk --sha`: ok (34 строки), 12:24. Боевой прогон `--write` 12:30–13:13 (2609 с, R = 64). Затем `--rederive` (13:13) — производные строки и ключ пересчитаны из сохранённых повторов CSV, без нового счёта (добавлены диагностические строки `dq_..._perrep`).

**admitted = НЕТ** ((а) да, (а′) НЕТ, (в) да). Результат записан как есть; по 5.6 реальный счёт не запускается, решение — владелец.

## Y.G1 — допуск AL-SYN: сиды, R, предпосылки
CHECK: `python3 -W ignore -m models_v2.s18.al_syn --check-pre`
EXPECT: `--check-pre: ok`, код 0
EVIDENCE: `--check-pre: ok`, rc 0 (не зависит от выходов AL-SYN; Z проверочных ≠ настроечным, 268, 269, 9000 + r, [20261113, r]; R = 64 = S.AL.TUNE.R; n1_ok ∧ n2 пройдены; мутанты AL-M4 (два), AL-M20 (4 + `run(R+1)` отказывает) пойманы; sha до и после равны)

## Y.G2 — допуск пересчитывается и выводится кодом
CHECK: `python3 -W ignore -m models_v2.s18.al_syn --check`
EXPECT: `--check: ok`, код 0
EVIDENCE: `--check: ok`, rc 0 (быстрый режим: пересчёт r = 0 всех 4 сценариев побитно = CSV, walk2 вызван по числу рядов; derive из CSV = CSV и ключ; admitted выведен кодом; мера e против F* своего сценария на F, мутанты AL-M17 и пороги AL-M5 пойманы; sha до и после равны). `AL_SLOW=1` — не запускался (≈ 44 мин).

## Y.G3 — синтетика не читает реальную RV
CHECK: `python3 -W ignore -m models_v2.s18.al_syn --check-iso`
EXPECT: `--check-iso: ok`, код 0
EVIDENCE: `--check-iso: ok`, rc 0 (шпион видел только [20261114, 270, 2, r]; READ_LOG без rv; AST без am_walk.ctx / x1_w3_core.load / cm_layers.inputs; мутанты AL-M7 пойманы)

## Y.G4 — расход и разброс раскрыты
CHECK: `python3 -W ignore -m models_v2.s18.al_syn --check-report`
EXPECT: `--check-report: ok`, код 0
EVIDENCE: `--check-report: ok`, rc 0 (полуширина share_e (а) 0,0352 ≤ 0,075; wall_sec 2609; sd, hw, диагностики (г)–(з) в CSV)

## Реестр
закрыто 4 из 4; ABANDON: 0; pending: 0. Тесты тестировщика `tests/test_s18_al_syn_*.py`: 154 passed, 1 skipped.
