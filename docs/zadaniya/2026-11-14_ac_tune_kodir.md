# Задание кодеру — лист AC-TUNE (Ж-271/Ж-272, этап AC): настроечный набор, Н.1 и правило числа повторов R, 14.11.2026 17:37 по date

Блоки владельца: `docs/zadaniya/2026-11-14_harj_k2s_blok.md` (Ж-271, п. 5), `docs/zadaniya/2026-11-14_harj_k2s2_blok.md` (Ж-272). Блоки владельца принимает только дирижёр (Ж-115). Весь проект **не перечитывать**.

## Контракт
`docs/otchety/harj_struct/S_AC_SPEC.md` разд. **5.7** (Н.1, Н.3, Н.4; ключ `S.AC.TUNE`; `S_AC_TUNE.csv`), разд. 4 (уровни А/Б, ряды), 5.2 (мера), 9 (API `ac_tune`, мутации листа); `S_AC_SPEC_ADD.md` (S-weak′ в AC-TUNE **не входит**, R без него). Гейт — `GATES_AC.md` N.G1. Входы: `models_v2/s18/ac_world.py` (sha f422fd21…), `ac_or.py`, ключ `S.AC.OR` в `docs/otchety/harj_x1/CHECKPOINT.json` (verdict «годен»; ḡ_full — знаменатель share), кэш `data/regen/harj_struct/AC/tune/`. Образец — `models_v2/s18/al_tune.py` (`n1_check`, `pick_R`) — импортом, **без правок**.

## Обязательно
- Только настроечный набор `[20261114, 271, 1, r]`, r = 0…15; сценарии S-mem′, S-int′, S-null′; ряды AM, AMT (и AMP, если требует 5.7); уровни А и Б; обе процедуры одним проходом через `al_rule.walk2` (боевой путь, класс № 182 в).
- Н.3 — **ровно** действующее правило: ŝd = max(sd_r share_new(AM; F_Б) на S-mem′, то же на S-int′), ddof = 1, знаменатель ḡ_full из `S.AC.OR`; R — наименьшее из {16; 32; 64; 96} с 1,645·ŝd/√R ≤ 0,075 (`al_tune.pick_R`); ни одно — R = 96 с пометкой. R не выбирать по прохождению.
- Кэш истин — из AC-OR; ключ кэша AC-OR записан со старым sha замыкания (отступление AC-OR: правка `ac_world.py` 17:14 одной строкой `SCEN["weak"]`, истины побитно те же). Если кэш не совпадает по ключу — перегенерировать текущим кодом и сверить неподвижную точку; числа обязаны совпасть.
- `write()`: все проверки до любой записи (№ 174/186); CHECKPOINT — слиянием ключа `S.AC.TUNE` (формат писателей: `json.dumps(c, ensure_ascii=False, indent=1, sort_keys=True)`, без перевода строки в конце; прочие ключи побитно те же). Реестр не трогать. `--check` только читает.
- Проверочный набор **не вызывать**.
- Модули `ac_world.py`, `ac_or*.py` и импорты не править (после AC-TUNE — заморозка).

## Владение
`models_v2/s18/ac_tune.py` (при необходимости `ac_tune_chk.py`), `docs/otchety/harj_struct/S_AC_TUNE.csv`, ключ `S.AC.TUNE`, кэш проходов в `data/regen/harj_struct/AC/tune/` (новые файлы, не переписывать файлы AC-OR); scratchpad `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/ac_tune/`. Тесты не писать.

## Правила
`.claude/rules/polnota.md` целиком; `dannye.md`. Запрещено: `.env`, `test_locked/`, опционы, RVI, IV, реальная RV t⁺ окна D_M. ≤ 2 процессов счёта (`spawn`, потоки 1, `import torch` первым — № 152; синтетика под `amd_guard`). Время — по `date`. Запуск — `PYTHONPATH=. python3 -W ignore -m models_v2.s18.ac_tune …`; у каждого CLI-модуля — `if __name__ == "__main__"`. Команды: без `python3 -c`, без `2>&1`, без `/dev/null`, без heredoc/`printf`/`cat >`/`<<<` с записью, без `sed -i`. Долгий счёт — в фоне с выводом в файл scratchpad.

## Ответ дирижёру (≤ 500 слов)
Первой строкой — Н.1 (ok / нет), ŝd по S-mem′ и S-int′, R; затем Н.4 справочно (share на А и Б, обе процедуры, средние); сделано / не сделано / проверено (команды) / отступления / требует решения; «закрыто N из M».
