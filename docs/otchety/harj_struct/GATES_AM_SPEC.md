# GATES — S-AM-SPEC: аудит К2 (скорость памяти по обороту) и спецификация до счёта, arhitektor, 13.11.2026 (записано 18:01 по `date`, до первой правки; EVIDENCE — 18:18)

Задание: `docs/zadaniya/2026-11-13_am_arhitektor.md`; блок Ж-268. `<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/am`.
Входы до работы (sha256[:16], 18:01): `rck.parquet` 97d6fff21834f09e; `CM/feat.parquet` e31691e0d0dfff1f; `ALL_TRIALS.csv` 334b817d54d146c1; `CHECKPOINT.json` d818c1a2e84f1d61; `RD/rcd.parquet` 88b6b8e2e25fc3dc; `W5/w5g.parquet` 0ae40e1bcc7691e1.

## G1 — префикс AM свободен до записи спецификации (класс № 182 а)
CHECK: `python3 <sp>/prefix_chk.py`
EXPECT: `PREFIX FREE` (нет `S_AM_*`, `models_v2/s18/am_*.py`, `tests/test_s18_am_*.py`, `data/regen/harj_struct/AM/`, ключей `S.AM.*` в CHECKPOINT, строк `S-AM*` в ALL_TRIALS), код 0
EVIDENCE: 18:02 (до начала записи `S_AM_SPEC.md` в 18:12): `PREFIX FREE`, rc=0. Повтор в 18:17 без флага даёт `PREFIX BUSY: …S_AM_SPEC.md; …am_spec_chk.py` (rc=1) — это собственные файлы этой работы; с `--after` (свои файлы допущены) — `PREFIX FREE`, rc=0. То же проверяет `am_spec_chk --pre` (ok).

## G2 — правило обработки оборота записано до описательного расчёта, раздел не менялся после снимка
CHECK: `python3 <sp>/snap.py --verify`
EXPECT: `SNAP OK` (sha256 раздела 3.1 `AM_AUDIT.md` = sha снимка; снимок снят раньше `desc.json`)
EVIDENCE: 18:18: `snapshot f476a7c1971e835b at 13.11.2026 18:06:20; now f476a7c1971e835b; desc.json mtime 18:07:57` → `SNAP OK`, rc=0

## G3 — числа раздела данных `AM_AUDIT.md` совпадают с пересчётом (бары SBER, без цели t⁺ D_M)
CHECK: `python3 -W ignore <sp>/am_desc.py --check`
EXPECT: `DESC OK` (все ключи `desc.json`, процитированные в `AM_AUDIT.md`, пересчитаны и равны), код 0
EVIDENCE: 18:17: `keys 251; mismatched 0` → `DESC OK`, rc=0. Сверка «число в тексте = desc.json» для текста раздела 3.2 — вручную при написании (ручная часть: числа текста округлены, команда сверяет пересчёт с файлом, не текст)

## G4 — ссылки файл:строка таблицы отличий существуют и содержат названный элемент
CHECK: `python3 <sp>/cites_chk.py`
EXPECT: `CITES OK n/n`, код 0
EVIDENCE: 18:18: `refs 47 (уникальных 41); с ожидаемым фрагментом 40` → `CITES OK 47/47`, rc=0 (первый прогон 18:08 — FAIL 3: S_A_SPEC :81/:93 → :76/:97, hv2_qlog :2 → :3, S_C_SPEC :59 → :57; исправлено в тексте аудита)

## G5 — спецификация согласована: разделы, ряды, вложение, мутации, sha входов, N реестра
CHECK: `python3 -W ignore -m models_v2.s18.am_spec_chk --all`
EXPECT: `--all: ok`, код 0
EVIDENCE: 18:17: rc=0; `--sha: ok` (27 строк), `--pre: ok` (база S.IV.registered 873 / 3451), `--rows: ok`, `--mut: ok` (16), `--gates: ok` (25), `--cites: ok` (47), `--audit: ok` (правило f476a7c1971e835b), `--formula: ok` (пример → 5,2, span 3), `--all: ok`; повтор 18:18 после правки шапок — `--all: ok`. Мутации самой проверки (`<sp>/chk_mut.py`, в памяти): 4/4 пойманы (чужой sha снимка; база N 872; τ с a_s; S-AMX params 6)

## G6 — работа только читала: сохранённые ряды, реестр и CHECKPOINT не изменились
CHECK: `shasum -a 256 data/regen/harj_struct/R/rck.parquet data/regen/harj_struct/CM/feat.parquet docs/otchety/harj_x1/ALL_TRIALS.csv docs/otchety/harj_x1/CHECKPOINT.json data/regen/harj_struct/RD/rcd.parquet data/regen/harj_x1/W5/w5g.parquet`
EXPECT: те же sha256, что в шапке
EVIDENCE: 18:17: 97d6fff21834f09e, e31691e0d0dfff1f, 334b817d54d146c1, d818c1a2e84f1d61, 88b6b8e2e25fc3dc, 0ae40e1bcc7691e1 — совпадают

## G7 — записаны только файлы из владения
CHECK: `git status --short docs/otchety/harj_struct models_v2/s18 tests data/regen/harj_struct`
EXPECT: новые только `AM_AUDIT.md`, `GATES_AM_SPEC.md`, `S_AM_SPEC.md`, `GATES_AM.md`, `models_v2/s18/am_spec_chk.py` (прочие строки — были до 18:01)
EVIDENCE: 18:17: `git status` неприменим — каталог `models_v2/s18/` целиком не отслеживается (`?? models_v2/s18/`). Выполнена равносильная проверка: `find docs/otchety/harj_struct models_v2/s18 tests data/regen/harj_struct docs/otchety/harj_x1 -type f -newermt "2026-11-13 18:00:00" -not -name "*.pyc"` → ровно 5 файлов: GATES_AM_SPEC.md, S_AM_SPEC.md, GATES_AM.md, models_v2/s18/am_spec_chk.py, AM_AUDIT.md. Отступление в команде CHECK записано здесь, гейт не переписан

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 7 из 7; ABANDON: 0; pending: 0 (G3 и G7 — с оговорками в EVIDENCE)
