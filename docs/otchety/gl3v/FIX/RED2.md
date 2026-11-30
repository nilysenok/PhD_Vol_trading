# RED2: путь относительно корня через resolve() файла-ссылки

Причина: `Path(p).resolve().relative_to(ROOT)`. В изолированной копии `data/` — ссылка на основную копию; `resolve()` выводит путь из корня, `ValueError`.

Найдено в `models_v2/gl3v/**` (поиск `relative_to`, `relpath`, `realpath`, `samefile`):
- `t2tab/src.py:29` `rel` — дефект, исправлен.
- `tab3/load.py:25` `rel` — дефект, исправлен.
- `m7z/frz.py:28` — уже `os.path.abspath`, не дефект.
- Прочие `relative_to` применяются к путям, собранным от ROOT без `resolve()`, и не затронуты. `resolve()` остаётся только в `ROOT = Path(__file__).resolve().parents[3]` и в замыканиях импортов `m7z/gjr_close_run.py`, `common/fix_h_src.py`, `common/zapusk_zam.py` (пути к исходникам кода, не данных).

Правка: `Path(os.path.abspath(p)).relative_to(ROOT)`. Смысл прежний (какие файлы читаются, что хэшируется), вне корня по-прежнему `ValueError`; относительные пути в выходах не меняются.

Тест, красный до правки (2 из 3): `tests/test_gl3v_red2_rel_symlink.py`.

Проверено: `pytest -q tests/test_gl3v_t2tab_*.py tests/test_gl3v_red2_*.py` — 76 passed; `python3 -m models_v2.gl3v.t2tab.build --check` rc 0; `python3 -m models_v2.gl3v.tab3 --check` rc 0. `--write` не запускался: выходы не меняются. Строка № 229 в `.claude/rules/mutations.md`.
