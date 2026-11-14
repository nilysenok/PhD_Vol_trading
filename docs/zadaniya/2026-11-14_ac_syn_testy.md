# Задание тестировщику — листы AC-TUNE-T и AC-SYN-T (Ж-271/Ж-272), 14.11.2026 18:03 по date

Блоки владельца: `docs/zadaniya/2026-11-14_harj_k2s_blok.md` (Ж-271), `docs/zadaniya/2026-11-14_harj_k2s2_blok.md` (Ж-272). Блоки владельца принимает только дирижёр (Ж-115). Контракт: `docs/otchety/harj_struct/S_AC_SPEC.md` разд. 5.7, 5.8, 7, 9 (мутации листов AC-TUNE, AC-FREEZE, AC-SYN); `S_AC_SPEC_ADD.md` (AC-M26, AC-M27; A.G2, A.G3). Код: `models_v2/s18/ac_tune.py`, `ac_tune_chk.py` (готовы; `S.AC.TUNE`, `S_AC_TUNE.csv`, R = 96); `ac_syn.py`, `ac_syn_chk.py`, `ac_freeze.py` — пишет кодер параллельно (`docs/zadaniya/2026-11-14_ac_syn_kodir.md`); до их появления — тесты AC-TUNE и тесты AC-SYN по контракту.

## Тесты
- `tests/test_s18_ac_tune*.py`: правило R известным ответом (`al_tune.pick_R`: ŝd → R, граница 64/96, «ни одно — 96 с пометкой»); R не зависит от проверочного набора и S-weak′; Н.1 на боевом пути; `ac_tune --check` только читает (sha CSV, CHECKPOINT, реестра, `AC/` до/после); повторная запись — отказ; мутанты (R по прохождению, ddof = 0, знаменатель не ḡ_full, S-weak′ в ŝd).
- `tests/test_s18_ac_syn*.py`: admitted только из строк уровня Б (подмена А не меняет verdict; AC-M «А вместо Б»); части (а), (а′), (в) известными ответами на искусственных повторах; S-weak′ не в admitted и не в AC-DEC (AC-M26); Z S-weak′ = Z cal-сценариев (AC-M27); все отказы записи — до первой записи (копии CHECKPOINT/каталога; № 174/186); sha модуля изменён между «до» и «после» — отказ без записи (Y.G3); проверочный сид без флага — отказ; R ≠ `S.AC.TUNE.R` — отказ; `--check*` только читают.
- `tests/test_s18_ac_freeze*.py`: модуль замыкания отличается от `harj-x1:<путь>` или отсутствует там — отказ (на копии / подмене `git`-функции); список модулей совпадает с замыканием импорта `ac_syn`.
- Медленные — под `AC_SLOW=1`; боевых записей и проверочного набора — нет.

## Владение
`tests/test_s18_ac_tune*.py`, `tests/test_s18_ac_syn*.py`, `tests/test_s18_ac_freeze*.py`, при необходимости `tests/s18_ac_syn_helpers.py`; scratchpad `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/ac_syn_t/`. Код не менять; дефект автора — описать (xfail strict с причиной допустим).

## Правила
`.claude/rules/polnota.md`, `testy.md`, `proverka.md`. Запрещено: `.env`, `test_locked/`, опционы, RVI, IV, реальная RV t⁺ окна D_M, запись в боевые выходы, CHECKPOINT, реестр, `AC/`; проверочный набор. Тест в сеть не ходит. 1 процесс. Время — по `date`. Команды: без `python3 -c`, без `2>&1`, без `/dev/null`, без heredoc/`printf`/`cat >`/`<<<` с записью, без `sed -i`. Общий прогон: `pytest tests/test_s18_al_*.py tests/test_s18_ac_*.py` в обоих порядках.

## Ответ дирижёру (≤ 500 слов)
Первой строкой — пойманные мутации AC-TUNE / AC-SYN / AC-FREEZE и дефекты автора; затем сделано / не сделано / проверено (команды, passed) / отступления; «закрыто N из M».
