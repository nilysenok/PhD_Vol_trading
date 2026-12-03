замечания: 1

# Л12, раздел П — независимая проверка `a0cc82c7b..c57bb6f41`, 03.12.2026

Проверяющий в дереве ничего не менял, кроме этого файла. Скрипты, мутанты и логи лежат в `/Users/nilysenok/.claude/jobs/fb9a18aa/tmp/L12P/` (`own_sha.py`, `latent.py`, `mutp.py`, `mut_*.log`, `suite_T.log`, `chk_*.log`).

## Замечание

1. **`models_v2/gl3v/t4k1u/rep.py:329–338` (`check` → `compute`) и `data.py:23`: латентное чтение живого FIX не переведено на архив, и в гейтах об этом ничего нет.** Задание К п. 1 требует одного из двух: перевести на архив, если пересчёт равен, или доложить с выводом, если не равен. `GATES_L12K.md` не содержит ни гейта, ни отступления по этому пункту, есть только «rep.check() == []». Путь чтения: `data.load` → `t4k1/inp.model_frames` → `stat.final_rows.base_frames` → `ni_fix.exact_version` → `stat.series._live` (живой `FIX/FIX_h{h}.json`). Сейчас перевод возможен: `latent.py` подменил в процессе `series._live` на архив `9010324d` и сравнил точные версии HARJ/XGB/LGBM для h1 и h5. Все 6 совпадают: id, КЛ, роль, sha файлов рядов, `files_by_window`. Значит, пересчёт по архиву даёт то же, что и сейчас (`rep.check() == []`). Перевод можно сделать в `rep.check`/`compute` через снимок `series._SNAP` из архива, по образцу `t4c2/fixarch.py` и `t4k1p/rep.exact_fp`. `data.py` при этом не трогается: он входит в `CALC`, и его правка сломала бы `code_sha`. Если кодер доложил это дирижёру отдельно, замечание снимается с переносом в наблюдения. Воспроизведение: `python3 -W ignore /Users/nilysenok/.claude/jobs/fb9a18aa/tmp/L12P/latent.py` → «все точные версии равны: True»; `grep -n final_rows models_v2/gl3v/t4k1/inp.py`.

## Проверено

- **(1) K1U.** Правка `reg.py` меняет источник: `FIXES` указывает на `FIX/arhiv/FIX_h{1,5}_9010324d.json`, в хэш идёт имя `FIX_h{h}.json`, как при регистрации. Обработки исключений и списка допустимых sha нет. Собственный пересчёт `own_sha.py` по байтам (формула прочитана, `reg` не вызывался; PIN прочитан через ast) дал:
  - по архиву — `f2de6fbe2caf…`;
  - по живому FIX — `237e651bdf69…`;
  - по файлам `4098f1eb3~1` — `f2de6fbe2caf…`;
  - архив h1 и h5 побайтно равен живым манифестам на `4098f1eb3~1` (True, True).

  `REESTR.csv` прочитан через `csv`: 36 строк reg (18 для h1, 18 для h5) и 36 строк res; `params_sha` единственный — `f2de6fbe2cafdf25…`, `code_sha` — `9465f145908e…`. `reg.check()` → `[]`, `rep.check()` → `[]`, rc 0. `git diff --stat` диапазона по `REESTR.csv`, `T4/K1/`, `FIX_h{1,5,22}.json`, `FIX/arhiv/`, `m7`, `m7z` пуст. Вне `docs/plany/gl3_tekst/`, `docs/resheniya/` и `docs/zadaniya/` изменены только файлы владения К и Т: `t4k1u/reg.py`, 5 файлов COVERAGE, `FIG_ITOG_REESTR.md`, `GATES_L12K.md`, `GATES_L12T.md`, новый тест.
- **(2) COVERAGE и FIG**, построчно (`--word-diff`).
  - `FIG_ITOG_REESTR.md`: ровно 2 строки, 3.5 `5fe1d4c6be66`→`0b369edb59e6` и 3.6 `d387568459a9`→`5d1f23288412`, как в разборе. CSV, PNG и `FIG_UTVERZHDENIYA.md` не изменены.
  - `DISSERTATION_COVERAGE.md`/`.csv`: «на диске» у таблиц 3.6, 3.7, 3.9 docx — ровно три тройки sha из разбора. Статусы прежние.
  - `TSELI_12.md`, `STATUSY.md`: только строка «Входы».
  - `TSELI_12.csv` и `STATUSY.csv` не изменены.
  - Снимок `COV_SNAPSHOT.json`: 95 файлов, все равны диску.
- **(3) Мутанты** (в процессе, плагин `mutp.py`; набор `test_gl3v_r14h_k1u_arhiv.py`, `t4k1u_otst1.py`, `r14_k1u.py`). Все rc 1:
  - «живой FIX» — 7 failed, среди них `test_honest_check_green_and_params_sha_equals_registry` и `test_inputs_are_archive_files_not_live`;
  - «байт архива h1» — 3 failed: `test_honest_check_green…`, `t4k1u_otst1::test_card_amendment_3a…`, `…::test_both_versions…`;
  - свой: «имена h1/h5 переставлены в FIX_NAMES» — 5 failed (`test_honest_check_green…`, `test_honest_module_live_fix…`);
  - свой: «архив другого выпуска `e62e88e7`» — 7 failed.
- **(4)** `git diff --stat a0cc82c7b..HEAD -- tests`: только новый файл, +156 строк. Прежние тесты не тронуты.
- **(5)** Набор раздела Т: `331 passed in 123.63s`, rc 0. Каждая команда `--check` дала rc 0: `cov.build` («сверка ок»), `fig4.build` («ОК…»), `tab3` («OK…»), `svod.build`, `pres.build`, `otd.build`, `otd.otchet`.
- **(6)** Модули `t4*`, которые читают живой FIX (правок не вносил):
  - прямо: `t4c7/inputs.py:122–124` (`live_versions`, роли ядра) и `t4map/frames.py:32` (блок `hybrid`, `hybrid_dev`);
  - через `stat.final_rows`/`series` без снимка: `t4k1/inp.py` (K1, K1s, K1U), `t4k1/repfull.py`, `t4k1s/repfull.py`; `t4k1p/rep.py` — с отпечатком `exact_fp`;
  - sha FIX в шапке отчёта, при переиздании FIX `--check` ослабляется до сверки md с csv: `t4c6/rep_cmp.py:28`, `t4c7/rep_cmp.py:27`, `t4c8/rep_full.py:29`;
  - уже на архиве или копии: `t4c2/hchan`, `t4c4/t4c5` (`fixarch`), `t4c9/repfix9`, `t4cyc/src`.

## Наблюдения (правки не требуют)

- В `COV_SNAPSHOT.json` изменилось 11 файлов, а не 10 из разбора: добавился `FIG_ITOG_REESTR.md`, и в «Входах» сменился sha группы `FIG_ITOG_* (19)`. Это следствие `fig4 --write` и повторного `cov --write`, как велит задание К п. 4.
- Тест `_tree` копирует `reg.FIXES` модуля, а не `mod.FIXES` мутанта. Когда сам `reg` подменён в процессе, `test_mutant_is_caught[no_fix_names]` падает с Refusal, а не на свойстве. В обычном прогоне это безвредно.
- В снимок cov по-прежнему входит живой `VERIFY_STATUS_ITOG.csv` (замечание разбора, класс № 211). Задание этого не касается.

## Не проверено

- Отчёт кодера дирижёру я не видел (см. замечание 1).
- Пересчёт K1U по архиву целиком (`compute` под `_SNAP`) я не запускал: сравнил только точные версии.

`git status --porcelain --untracked-files=no` после всех проверок пуст (rc 0), HEAD `c57bb6f41`.
