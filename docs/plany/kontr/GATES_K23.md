# GATES K23 — базы `ostatok_beta_gruppy`, `ostatok_dva`, группировка `vse` (06.12.2026)

Копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Задание: `docs/plany/kontr/zadaniya/K23_beta_k_otrasli.md`. Контракт — `KARTOCHKA_11.md`.

| id | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| G1 | `python3 -m pytest tests/test_kontr_pr_k23_vse.py -q` | `vse`: 17 бумаг в одной группе; `otnositelno_gruppy`+`vse` = ручной счёт (корзина без самой бумаги); мутант «корзина включает бумагу» ловится | 9 passed (06.12 19:1x) |
| G2 | `python3 -m pytest tests/test_kontr_pr_k23_baza.py -q` (бета к корзине, `otrasli`/`vse`) + `_vse.py` (`pary` — ошибка загрузки) | `ostatok_beta_gruppy` = независимая формула numpy (МНК до t−1, корзина без бумаги); S1/S2; мутанты «β включает бар t», «корзина с самой бумагой» ловятся | 20 passed (baza), 9 passed (vse) |
| G3 | то же, `-k dva` | `ostatok_dva` = МНК с двумя регрессорами; вырожденное окно — сигнала нет; мутант «забыт второй фактор» ловится | `-k dva`: 11 passed; весь файл 20 passed |
| G4 | `python3 -m pytest tests/test_kontr_pr_k23_chestnost.py -q` | порча баров после t (бумаги, индекса, соседей) не меняет решений до t включительно; контроль значимости; мутанты ловятся | 34 passed |
| G5 | `python3 -m pytest tests/test_kontr_pr_k23_kesh.py -q` | общий источник в двух порядках = свежий источник (базы, группировки, `beta_okno`); мутанты ловятся | 97 passed |
| G6 | `krug --karta 1…10 --out <tmp>`; `cmp` с `docs/plany/kontr/pravila/`; `pytest tests/test_kontr_pr_k23_hesh.py -q` | все файлы побайтно равны; 246 хэшей прежних вариантов = эталон до K23 | 54 файла `KRUG_<N>*.csv` кругов 1–10, созданных `krug`: 54 равны, 0 различий (три файла `KRUG_4/5/6_poloviny.csv` `krug` не пишет); хэш-эталон `1aa59fc3…` посчитан кодом `git archive HEAD` и текущим — совпал; hesh: 3 passed |
| G7 | `python3 -m pytest tests/test_kontr_pr_k23_vorota.py -q` | ворота на синтетике с новой базой = прямой расчёт; круг = прямой расчёт, `n_sil`, `ansambl` | 9 passed |
| G8 | `python3 -m pytest tests/test_kontr_pr_*.py -q` | все зелёные | 1124 passed (было 952; +172 новых) |
| G9 | `git status --short` | только файлы владения; круг 11 и ворота на настоящих данных не запускались | изменены: `DVIZHOK.md`, `novye_bazy.py`, `proverka_k21.py`, `variant.py`; новые: `gruppy/vse.csv`, `GATES_K23.md`, 6 `tests/test_kontr_pr_k23_*.py`; каталог `moex_volatility/kontr/out/` — untracked до задания (след прежних запусков); ворота и круг 11 не запускались |
| G10 | `DVIZHOK.md` содержит «Дополнение K23» (таблица, формулы, прочтения, JSON, кэш) | раздел есть | `grep -n "Дополнение K23" DVIZHOK.md` — раздел в конце файла |
