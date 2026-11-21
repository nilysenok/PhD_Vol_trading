# GATES — оценка закрытых пар перспективного выпуска DRe (`models_v2/s18/dre_fwd_eval.py`), kodir-автор, 21.11.2026

Источники: `docs/zadaniya/2026-11-20_dre_paket.md` (Общее), `DRE/KRITERII.md` разд. 2, 6, 7, `PROCEDURA_DRE.md`, формат `dre-fwd-1` (`models_v2/s19/dre2_vypusk.py`).
Скрипты проверки — scratchpad `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/ev/` (`python3 -W ignore <скрипт>`, rc 0, строка `ok`). Тесты пакета пишет другой агент. Боевой `--write` не запускается (запускает координатор); пробы записи — через `--out <временный каталог>`.
Модуль только читает: `data/dre_fwd/*`, `data/fwd2/*`, `CHECKPOINT.json`, `ALL_TRIALS.csv` не трогает.

## G1 — RV цели двумя путями побитно (новые пары)
CHECK: python3 -W ignore ev/g1_rv.py
EXPECT: для каждой закрытой пары журнала RV цепочки (`daily.build_daily` через `fwd_k1.build_daily_sber`, цель = следующая строка дневного ряда, как `hp_har.target_of`) = RV независимого пути (бары основной сессии t⁺ при cut = t⁺, свой счёт r и Σr²·1e4, t⁺ по `cal_at`) побитно; ok
EVIDENCE: rc 0; «g1: 8 пар, RV цепочки = независимый путь побитно»; мутант (1+2e-16) пойман на 8 из 8; `g1 ok` (21.11)

## G2 — определение RV = rck побитно (архивные пары)
CHECK: python3 -W ignore ev/g2_rck.py
EXPECT: на последних 10 парах `rck.parquet` (t⁺ ≤ 2026-11-10) обе RV функции модуля = `rck.rv` побитно, и t⁺ пары = `rck.t_plus`; мутант (окно 10:00…18:50) отказан; ok
EVIDENCE: rc 0; 10 последних пар rck: цепочка и независимый путь = rck побитно; мутант 18:50 расходится на 9 из 10; `g2 ok`

## G3 — закрытость цели и перечень
CHECK: python3 -W ignore ev/g3_closed.py
EXPECT: цели 11.11…20.11 (8 строк retro) закрыты (main всех 18 инструментов в манифесте и бар 18:40 SBER); цель 23.11 (prospective, d 20.11) — «не закрыта», в таблицу пар не входит и в перечне; день без main в манифесте или без бара 18:40 — не закрыт; ok
EVIDENCE: rc 0; 11.11…20.11 закрыты; 23.11 — «не закрыта» (в перечне, не в таблице); без main MTSS и без бара 18:40 — не закрыт; `g3 ok`

## G4 — QLIKE и разности, известный ответ
CHECK: python3 -W ignore ev/g4_qlike.py
EXPECT: l(RV = F) = 0; l(RV = 2F) = 1 − ln 2; d¹ = L(W9) − L(DRe), d² = L(DRr) − L(DRe), D^b = d¹ − 0,03·L(b) на ручном примере; мутанты (знак d¹, 0,03 → 0,3, RV/F → F/RV) отказаны; ok
EVIDENCE: rc 0; `g4 ok` (нули, отрицательные и nan в RV/F — Refusal)

## G5 — сводка по статусам, без p и интервалов
CHECK: python3 -W ignore ev/g5_summary.py
EXPECT: `prospective` и `retro` считаются раздельно (число пар, средние QLIKE рядов, сумма и среднее d¹, d², D^K2, D^K3, Δ % к W9 и к DRr, A_K2, A_K3); пустой статус — «нет закрытых пар», не нули; в выводе нет слов p-значение / интервал / решение; известный ответ на синтетике; ok
EVIDENCE: rc 0; `g5 ok`; мутант «статусы смешаны» даёт n = 3 ≠ 2; база 0 даёт nan, не ошибку (добавлено после первого красного прогона g5 — ZeroDivisionError, исправлено `pct`)

## G6 — `--show` ничего не пишет и показывает retro
CHECK: python3 -W ignore ev/g6_show.py
EXPECT: снимок `data/dre_fwd`, `data/fwd2`, `DRE/` до и после `--show` совпадает; в выводе 8 пар retro (RV, QLIKE DRe/DRr/W9/K1/K2/K3), цель 23.11 «не закрыта», строки «нет выпуска» — перечнем; rc 0
EVIDENCE: rc 0; `g6 ok` (снимок data/dre_fwd, data/fwd2, DRE, harj_x1 не изменился; 8 строк retro)

## G7 — `--write`: шапка, версии, только дописывание (во временный каталог)
CHECK: python3 -W ignore ev/g7_write.py
EXPECT: `--write --out TMP` создаёт `FWD_EVAL.csv` и `FWD_EVAL.md` с шапкой (sha кода, sha и длина журнала и манифеста, время); повтор с тем же содержимым — noop, файлы не тронуты (sha и mtime); иное содержимое (дописанная строка журнала в копии) — новый `FWD_EVAL_<дата>.csv/.md`, старые байты те же; боевой каталог DRE не изменён; ok
EVIDENCE: rc 0 (`g78_write_check.py`): запись, шапка, повтор — noop (sha и mtime те же), дописанная строка журнала в копии — `FWD_EVAL_2026-11-21.csv/.md`, старые байты те же; снимок DRE и data/dre_fwd не изменён; `g78 ok`

## G8 — `--check` пересчитывает последнюю версию и ловит порчу
CHECK: python3 -W ignore ev/g8_check.py
EXPECT: на записи G7 `--check --out TMP` rc 0 и ничего не пишет (снимок); подмена значения в CSV, подмена sha журнала в шапке, правка прежней строки журнала (префикс не совпал) — rc 1; новые строки журнала после записи — rc 0 с пометкой «не записаны»; ok
EVIDENCE: rc 0 (`g78_write_check.py`): --check rc 0, снимок не изменился; подмена l_DRe, подмена sha шапки, правка прежней строки журнала — rc 1; дописанная строка — rc 0. Пометка «закрытых пар, не записанных» проверена только по коду (новых закрытых пар в пробе не было — ❓ без реальной проверки)

## G9 — размер и запреты
CHECK: wc -l models_v2/s18/dre_fwd_eval.py; python3 -W ignore ev/g9_static.py
EXPECT: ≤ 400 строк, функции ≤ 40 строк; нет вызовов записи вне `--write` (open(..., "w"), write_text, to_csv, append_line вне функции записи); не импортируются обучатели; ok
EVIDENCE: rc 0; `g9 ok: 309 строк`; функций > 40 строк нет; запись только `write_once` в `do_write`
