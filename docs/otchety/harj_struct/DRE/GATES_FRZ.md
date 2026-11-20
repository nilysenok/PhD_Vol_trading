# GATES — инструмент заморозки раунда DRe `models_v2/s19/dre2_freeze.py` (kodir, 20.11.2026)

Владение: `models_v2/s19/dre2_freeze.py`, этот файл. Проверочные скрипты — scratchpad `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/frz/` (`python3 -W ignore <скрипт>`). Боевой `FREEZE_r3.json` не пишется; пробная запись — только во временный путь.

## G1 --plan: состав и самопроверка
CHECK: python3 -W ignore -m models_v2.s19.dre2_freeze --plan
EXPECT: rc 0; печатает число files / artifacts, версии пакетов, время прогона `--check-arx`; `files` ⊇ `closure_mine.txt` и ⊇ замыкание карты разд. 4; `artifacts` ⊇ 48 артефактов карты и 40 энкодеров `tcn_w5`, `accepted.json`, `feat_registry.json`, `X2_DECISION.json`; ничего не пишет
EVIDENCE: rc 0, 81 с; files: 308, artifacts: 124, sha_code 9048bfb0…44cf; карта 296/48; closure_mine 307; packages python 3.9.6, numpy 2.0.2, pandas 2.3.3, scipy 1.13.1, torch 2.8.0, xgboost 2.1.4, lightgbm 4.6.0; исключено `data/fwd2/manifest.jsonl`; «самопроверка: ok» (вывод `frz/plan.txt`). files = 307 + сам `dre2_freeze.py`

## G2 --write во временный путь принимается `dre2_run.load_freeze`
CHECK: python3 -W ignore frz/g2_write.py
EXPECT: rc 0; файл записан; `load_freeze` возвращает (sha_code, sha файла); `v` = `dre-freeze-r3`; ключи files/artifacts/packages/sha_code
EVIDENCE: rc 0; «g2 ok», files 308, artifacts 124; load_freeze принял `frz/FREEZE_try.json`; sha_code = closure_sha(files)

## G3 повторная запись не перезаписывает
CHECK: python3 -W ignore frz/g3_twice.py
EXPECT: rc 0; второй `--write` в тот же путь — отказ (rc ≠ 0), sha файла не изменился
EVIDENCE: rc 0; «g3 ok»: CLI отказал сразу (до прогона), `write_once` отказал, sha не изменился

## G4 подмена sha и удаление обязательного файла дают отказ load_freeze
CHECK: python3 -W ignore frz/g4_tamper.py
EXPECT: rc 0; подмена sha файла из files — Refusal; подмена sha артефакта — Refusal; удаление ключа `scripts/fwd/otkrytie_raschet.py` и модуля `models_v2/s19/*.py` из files — Refusal; чужая версия пакета — Refusal
EVIDENCE: rc 0; «g4 ok»: 8 мутантов (sha файла, sha артефакта, без otkrytie, без s19-модуля, без dre2_freeze, пакет, sha_code, артефакт отсутствует) — все Refusal

## G5 самопроверка ловит неполный состав
CHECK: python3 -W ignore frz/g5_selfcheck.py
EXPECT: rc 0; из files убран один файл замыкания карты / один из closure_mine → отказ с перечнем; из artifacts убран артефакт карты / `tcn_w5_2018_s0.npz` → отказ с перечнем
EVIDENCE: rc 0; «g5 ok»: честный состав — [], четыре мутанта пойманы с именем файла; `build` на трассе без энкодеров — отказ (43 недостающих)

## G6 чтение только; цены новых дней не читаются; боевой FREEZE не тронут
CHECK: python3 -W ignore frz/g6_readonly.py
EXPECT: rc 0; ни один путь из `data/fwd2/` в files/artifacts; боевой `DRE/FREEZE_r3.json` не существует до и после; снимок каталога DRE/ и `data/dre_fwd`, `data/fwd2` до и после `--plan` равен
EVIDENCE: rc 0; «g6 ok»; `FREEZE_r3.json` отсутствует (ls: No such file)

## G7 размер и синтаксис
CHECK: wc -l models_v2/s19/dre2_freeze.py && python3 -m py_compile models_v2/s19/dre2_freeze.py
EXPECT: ≤ 300 строк; rc 0
EVIDENCE: 237 строк; py_compile rc 0
