# GATES — S-AC-SPEC: согласованная синтетическая проверка памяти внутри гибрида (Ж-271 пп. 3–6), arhitektor, 14.11.2026 (записано 16:11 по `date`, до проб и первой правки кода; EVIDENCE — по ходу)

Задание: `docs/zadaniya/2026-11-14_ac_arhitektor.md`; блок Ж-271. `<sp>` = `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/ac`.
Входы до первой правки (sha256[:16], 16:11): `rck.parquet` 97d6fff21834f09e; `RD/rcd.parquet` 88b6b8e2e25fc3dc; `AM/feat_am.parquet` 12a4672ddbb4c1e6; `AM/feat_amt.parquet` 896ce1affff20ad1; `AM/feat_amp.parquet` fbf484cae3802883; `AM/act.parquet` d1fb6ada943a7137; `W5/w5g.parquet` 0ae40e1bcc7691e1; `ALL_TRIALS.csv` 6bf72cb1c249e8dc; `CHECKPOINT.json` 73d75b522a16f386; `S_AL_SYN.csv` 7a15597dd3b934f0; `S_AL_SPEC.md` 67d4b8e6cf86be90.
До записи этого файла: только чтение документов и кода (без проб и записей).

## G1 — префикс AC свободен (кроме листа AC-DX и файлов этой работы), база N реестра
CHECK: `python3 -W ignore -m models_v2.s18.ac_spec_chk --pre`
EXPECT: `--pre: ok` — нет чужих `S_AC_*`, `AC_*` (кроме `AC_DX*`), `GATES_AC*` (кроме `GATES_AC_DX.md` и файлов этой работы), `models_v2/s18/ac_*.py` (кроме `ac_dx*.py` и `ac_spec_chk.py`), `tests/test_s18_ac_*.py` (кроме `test_s18_ac_dx_*`), `data/regen/harj_struct/AC/`, ключей `S.AC*`, строк `S-AC*` в реестре; база N напечатана и равна числу в спецификации; код 0
EVIDENCE: 16:32:30 (в составе `--all`): `база N: S.AL.registered n = 877, n_wide = 3459`, `--pre: ok`, rc=0. Первичная проверка 16:09 (до записей): `ls`/`grep` — `S_AC*`, `AC_*`, `ac_*.py` в `models_v2/s18` и `tests` нет; ключей `S.AC` 0, строк `S-AC` 0; каталога `data/regen/harj_struct/AC` нет

## G2 — согласованный генератор истины: F* — неподвижная точка рабочих слоёв X1/W5 над C* при Y = F*·Z (побитно)
CHECK: `python3 -W ignore <sp>/gen_probe.py --fixed`
EXPECT: для сценариев S-mem′, S-int′, S-null′ на настроечном r = 0: `layers(Y; B, C*).F == F*` побитно (0 несовпадений из 2198); число итераций Пикара до побитной остановки и время напечатаны; READ_LOG без rv; код 0
EVIDENCE: 16:14:19: `один вызов слоёв: 0.42 с`; `mem: итераций 42, сошлось True, 10.4 с; layers(F*·Z).F ≠ F*: 0 из 2198`; `int: 64, 15.7 с; 0 из 2198`; `null: 47, 11.4 с; 0 из 2198`; `rob: 64, 15.6 с; 0 из 2198` (сверх объявленного — S-rob′); `READ_LOG с rv: []`; вызовы шума только `(20261114, 271, 1)`; `--fixed: ok`, rc=0

## G3 — генератор PIT: будущее не входит в состояние дня d
CHECK: `python3 -W ignore <sp>/gen_probe.py --pit`
EXPECT: для ≥ 6 дат D (по месяцам): замена Z_j для пар с t⁺_j > D (×7 и перестановка) не меняет F*_d, π*_d, β*_d ни на одном d ≤ D побитно; мутант «Y_{t⁺} дня d в состоянии дня d» (сдвиг Y на −1 позицию перед слоями) меняет F* — пойман; код 0
EVIDENCE: 16:15:19–16:19:53 (S-int′, r = 0): D = 2018-11-01, 2020-03-02, 2021-07-01, 2022-12-01, 2024-04-01, 2025-08-01, каждая ×7 и перестановка — `F*, π*, β* побитно равны: True` (12 из 12); `мутант «Y следующей пары в состоянии дня d»: сошёлся False/False; будущее изменило F* до D: True (пойман: True)`; `READ_LOG с rv: []`; `--pit: ok`, rc=0

## G4 — вложение: при C = C* рабочая рекурсия уровня Б воспроизводит F* побитно, уровень А — с объявленным допуском
CHECK: `python3 -W ignore <sp>/gen_probe.py --nest`
EXPECT: Б: `cm_layers.layers(x[rv := Y], C*, gap).F == F*` побитно; А: max |F_A(C*)/F* − 1| ≤ 1e-12 (F_A = exp((1 − π*)·ln B + π*·ln C* + β*·g)); при θ = 0 уровень Б над cfg8 = базовый уровень F⁰(Y) побитно; код 0
EVIDENCE: 16:15:19: `mem: уровень Б (assemble над C*) ≠ F*: 0 из 2198; уровень А max|F_A/F* − 1| = 2.22e-16`; `int: 0 из 2198; 4.44e-16`; `null: 0 из 2198; 4.44e-16`; `null: F(0) рабочего ctx с уровнем L⁰(Y) против L⁰.F: max отн. 4.44e-16; L⁰.F ≡ F* побитно: True`; `--nest: ok`, rc=0. Оговорка: «θ = 0 ⇒ F⁰(Y) побитно» выполнено как L⁰.F ≡ F* побитно на S-null′ и exp(ctx.lnf0) = L⁰.F до 4,4·10⁻¹⁶ (ctx.lnf0 считается через ln_f — побитно невозможно, допуск 1e-12 объявлен в W.G2)

## G5 — проба доступного преимущества часов на конечном F (настроечный набор, оценка, не замер)
CHECK: `python3 -W ignore <sp>/gfull_probe.py`
EXPECT: печать правила поиска θ_T^or (объявлено в `<sp>/DECL.md` до первого прогона), θ_T^or, e(F_or,AMT) и e(F_or,AM) = 0 по повторам r = 0…3 настроечного набора для S-mem′ и S-int′; g_full, его среднее и нижняя граница 90 % (с пометкой «проба, 4 повтора»); READ_LOG без rv; проверочный набор не трогался (вызовов шума с [20261114, 271, 2, ·] — 0); код 0
EVIDENCE: правило — `<sp>/DECL.md` п. 4 (16:13, до проб). Первый прогон 16:21 оборван архитектором (своя ошибка: ctx прохода `--walk` на D с rv ≡ 1; числа θ_T^or/g_full S-mem′ этого прогона совпали со вторым). Второй прогон 16:25–16:29 (`<sp>/gfull_out2.txt`, rc=0): S-mem′ θ_T^or = θ_NM, g_full по r 0,002032; 0,003142; 0,002788; 0,002768, среднее 0,002682, нижняя 90 % 0,002133; S-int′ g_full 0,012966; 0,012229; 0,014573; 0,013749, среднее 0,013379, нижняя 0,012192; ±0,05 — снижение 0,00 % / 0,01 %; e(F_A,AM(θ*)) = 0. S-rob′ 16:29–16:31 (`<sp>/gfull_rob.txt`, rc=0): среднее 0,015084, нижняя 0,013112. `READ_LOG с rv: []; вызовов шума вне настроечного набора: 0`. Пометка: проба, 4 повтора

## G6 — сиды: проверочный набор не совпадает с настроечным и с сериями 268, 269, 270, IV, 9000 + r
CHECK: `python3 -W ignore -m models_v2.s18.ac_spec_chk --seeds`
EXPECT: `--seeds: ok` — Z проверочных [20261114, 271, 2, r], r = 0…95, не равны ни одному Z настроечных [20261114, 271, 1, r] и серий [20261113, 268, r], [20261114, 269, r], [20261114, 269, 998], [20261114, 270, 1|2, r], [20261113, r], 9000 + r (r = 0…95); код 0
EVIDENCE: 16:32:30 (в составе `--all`): `сиды (cal): проверочных 96, прочих 673; совпадений Z 0, совпадений первого значения 0`, то же для `stress`; `--seeds: ok`, rc=0. Мутация «проверочный = настроечный» поймана (`<sp>/chk_mut.py`)

## G7 — спецификация согласована: строки реестра, пороги, мутации с гейтами листов, гейты листов с CHECK/EXPECT/EVIDENCE, sha входов, ссылки файл:строка
CHECK: `python3 -W ignore -m models_v2.s18.ac_spec_chk --all`
EXPECT: `--all: ok`, код 0; sha каталогов до и после равны
EVIDENCE: 16:32:30: `--sha: ok` (45 строк), `--pre: ok`, `--rows: ok`, `--mut: ok` (24), `--gates: ok` (18), `--cites: ok` (31), `--seeds: ok`, `--dx: ok` (26 чисел), `--all: ok`, rc=0 (сообщения «проверка изменила файлы» нет). Первый прогон 16:30 — FAIL (счётчик гейтов 19 ≠ 18; ссылок 15 < 20) — исправлено в документах. Мутации проверки (`<sp>/chk_mut.py`, копии в `<sp>/mut/`, 16:31): 13 из 13 пойманы (число раздела 2; несуществующий ключ; сид valid = tune; гейт без EVIDENCE; счётчик; мутация без гейта; необъявленный гейт; строка реестра без Ж-271; N; порог 0,10; sha входа; ссылка :9999; база N 876)

## G8 — раздел «что показали сохранённые повторы AL» ссылается на выход AC-DX (числа — из `AC_DX.csv`, не вписаны вручную), либо помечен «❓ ждёт AC-DX»
CHECK: `python3 -W ignore -m models_v2.s18.ac_spec_chk --dx`
EXPECT: `--dx: ok` — если `AC_DX.csv` есть: каждое число раздела 2 спецификации найдено в `AC_DX.csv` по ключу; если нет — в разделе 2 есть «❓ ждёт AC-DX» и гейт остаётся открытым (rc ≠ 0, печать «нет AC_DX.csv»)
EVIDENCE: 16:32:30: `раздел 2: 26 чисел сверено с AC_DX.csv (048793c1d990b656)`, `--dx: ok`, rc=0 (AC-DX готов и перепроверен дирижёром 16:15). Мутации «число подменено», «ключа нет» пойманы

## G9 — работа только читала: сохранённые ряды, реестр, CHECKPOINT, `S_AL_*` не изменились
CHECK: `shasum -a 256 data/regen/harj_struct/R/rck.parquet data/regen/harj_struct/RD/rcd.parquet data/regen/harj_struct/AM/feat_am.parquet data/regen/harj_struct/AM/feat_amt.parquet data/regen/harj_struct/AM/feat_amp.parquet data/regen/harj_struct/AM/act.parquet data/regen/harj_x1/W5/w5g.parquet docs/otchety/harj_x1/ALL_TRIALS.csv docs/otchety/harj_x1/CHECKPOINT.json docs/otchety/harj_struct/S_AL_SYN.csv docs/otchety/harj_struct/S_AL_SPEC.md`
EXPECT: те же sha256, что в шапке (CHECKPOINT и реестр — если их не изменил параллельный лист; тогда сверка — ключей `S.AC*` и строк `S-AC*` нет)
EVIDENCE: 16:32:23: 97d6fff21834f09e, 88b6b8e2e25fc3dc, 12a4672ddbb4c1e6, 896ce1affff20ad1, fbf484cae3802883, d1fb6ada943a7137, 0ae40e1bcc7691e1, 6bf72cb1c249e8dc, 73d75b522a16f386, 7a15597dd3b934f0, 67d4b8e6cf86be90 — все 11 совпадают с шапкой, rc=0

## G10 — записаны только файлы из владения
CHECK: `find docs/otchety/harj_struct models_v2/s18 tests data/regen/harj_struct docs/otchety/harj_x1 -type f -newermt "2026-11-14 16:11:00" -not -name "*.pyc"`
EXPECT: из моих — ровно `S_AC_SPEC.md`, `GATES_AC.md`, `GATES_AC_SPEC.md`, `models_v2/s18/ac_spec_chk.py`; файлы листа AC-DX (`ac_dx*`, `AC_DX*`, `GATES_AC_DX.md`, `tests/test_s18_ac_dx_*`) и другие агенты дирижёра — перечисляются отдельно
EVIDENCE: 16:32:23: мои — `S_AC_SPEC.md`, `GATES_AC.md`, `GATES_AC_SPEC.md`, `models_v2/s18/ac_spec_chk.py`; листа AC-DX — `AC_DX.md`, `AC_DX.csv`, `AC_DX_REPS.csv`, `GATES_AC_DX.md`, `models_v2/s18/ac_dx.py`, `ac_dx_tab.py`, `tests/test_s18_ac_dx_{tamper,real,tab}.py`; других нет. Скрипты проб — только в `<sp>/`. rc=0

## Дополнение Ж-272 (`S_AC_SPEC_ADD.md`; гейты записаны 17:12 по `date`, после первой правки дополнения 17:08–17:11 — отступление: гейты дописаны после текста и кода, порядок поручения «до работы» нарушен; EVIDENCE — по выполненным командам)

## G11 — основная спецификация не изменена
CHECK: `PYTHONPATH=. python3 -W ignore -m models_v2.s18.ac_spec_chk --add-main`
EXPECT: `S_AC_SPEC.md sha256 baca3c717b3eafd8 (коммит 98ddd38e: baca3c717b3eafd8)`, `--add-main: ok`, rc 0
EVIDENCE: 17:11:24: `S_AC_SPEC.md sha256 baca3c717b3eafd8 (коммит 98ddd38e: baca3c717b3eafd8)`, `--add-main: ok`, rc=0 (sha версии коммита — `git show 98ddd38e:… | shasum`, 17:08: baca3c717b3eafd8). Мутация «основной файл изменён» поймана

## G12 — дополнение согласовано: S-weak′ (θ*, диагностика), правило замены по оракулу, фраза, m = 13, гейты A.G1–A.G6 с CHECK/EXPECT/EVIDENCE, мутации AC-M25…AC-M31 с гейтами
CHECK: `PYTHONPATH=. python3 -W ignore -m models_v2.s18.ac_spec_chk --add-doc`
EXPECT: `дополнение: гейтов 6, мутаций 7`, `--add-doc: ok`, rc 0
EVIDENCE: 17:11:24: `дополнение: гейтов 6, мутаций 7`, `--add-doc: ok`, rc=0. Мутации проверки (`<sp>/chk_mut.py`, 17:11): фраза удалена, гейт без EVIDENCE, мутация без гейта — пойманы

## G13 — абзац ограничений: 8 чисел из ключей `S_AL_SYN.csv` и `AC_DX.csv`
CHECK: `PYTHONPATH=. python3 -W ignore -m models_v2.s18.ac_spec_chk --add-num`
EXPECT: `ограничения: 8 чисел сверено…`, `--add-num: ok`, rc 0
EVIDENCE: 17:11:24: `ограничения: 8 чисел сверено с S_AL_SYN.csv и AC_DX.csv`, `--add-num: ok`, rc=0. Мутации «число подменено», «ключа нет» пойманы

## G14 — эталон правила фразы `phrase_ref`: все сочетания и известные ответы
CHECK: `PYTHONPATH=. python3 -W ignore -m models_v2.s18.ac_spec_chk --add-phrase`
EXPECT: `правило фразы: 96 сочетаний, фраза в 5; известных ответов 5`, `--add-phrase: ok`, rc 0; мутанты эталона («без условия (iii-н)», «без (ii)») пойманы `<sp>/chk_mut.py`
EVIDENCE: 17:11:24: `правило фразы: 96 сочетаний, фраза в 5; известных ответов 5`, `--add-phrase: ok`, rc=0; 17:11:48 `<sp>/chk_mut.py`: оба мутанта эталона пойманы, всего 21 из 21, rc=0

## G15 — Z не зависит от сценария: S-weak′ не меняет Z остальных; полная проверка с дополнением
CHECK: `PYTHONPATH=. python3 -W ignore -m models_v2.s18.ac_spec_chk --add-z` и `PYTHONPATH=. python3 -W ignore -m models_v2.s18.ac_spec_chk --all`
EXPECT: `z_of(name, r, kind)`; настроечный cal r = 0…95 — 96 из 96 побитно с `iv_syn.noise`; `--all: ok` (включая `--add`), rc 0; журнал `ac_world.CALLS` проверкой не загрязнён
EVIDENCE: 17:11:24 `--add-z`: `Z: z_of(name, r, kind); SCEN['weak'] = не добавлен; настроечный cal r = 0…95 — 96 из 96 побитно`, rc=0 (проверочный набор через `ac_world` не вызывался; записи проверки в `CALLS` удаляются в том же процессе). 17:12:03 `--all`: все режимы ok, `--add: ok`, `--all: ok`, rc=0. Оговорка: `SCEN["weak"]` ещё не добавлен листом AC-CORE — после добавления `--add-z` сверит θ* и вид шума

## ABANDON (только с причиной; гейт не удалять и не переписывать)
нет

## Реестр
закрыто 15 из 15 (основная часть G1–G10, дополнение Ж-272 G11–G15); ABANDON: 0; pending: 0. Оговорки: G4 — «θ = 0 побитно» выполнено через L⁰.F ≡ F* на S-null′ и допуск 1e-12 для ctx.lnf0; G5 закрыт вторым прогоном (первый оборван из-за своей ошибки, класс AC-M23)
