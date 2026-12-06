# GATES K24 — `tf_signala = 1w` (недельные бары) — 06.12.2026

Копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Задание: `docs/plany/kontr/zadaniya/K24_nedelnye_bary.md`. Контракт — `KARTOCHKA_13.md`, «Определение нового поля».

| id | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| G1 | `python3 -m pytest tests/test_kontr_pr_k24_bar.py -q` | недельный бар (open/high/low/close/volume) и z = независимая формула pandas/numpy; мутант «в неделю входят дни следующей недели» ловится | 4 passed (06.12 21:56) |
| G2 | `python3 -m pytest tests/test_kontr_pr_k24_den.py -q` | день известности: праздник в пятницу, суббота торговая, у бумаги нет бара в L(W), последняя неделя ряда; мутанты «виден в среду», «календарная пятница» ловятся | 13 passed |
| G3 | `python3 -m pytest tests/test_kontr_pr_k24_signal.py -q` | сигнал только в день известности, один раз; `max_bar` в днях; выход `z` по последнему известному недельному бару; мутанты «`max_bar` в неделях», «сигнал переносится на дни недели» ловятся | 8 passed |
| G4 | `python3 -m pytest tests/test_kontr_pr_k24_chestnost.py -q` | порча дневных баров после дня решения (бумаги, индекса; с дивидендами и без) не меняет решений до него включительно; контроль значимости; мутант ловится | 5 passed |
| G5 | `python3 -m pytest tests/test_kontr_pr_k24_kesh.py -q` | `1w` и `1d` на общем источнике в двух порядках = свежий (30 пар); мутант «ключ без `den` и дивидендов» ловится | 34 passed |
| G6 | `python3 -m pytest tests/test_kontr_pr_k24_oshibki.py -q` | `1w` с `tf_vhoda` ≠ `1d`, `trend.tf`/`rynok.tf` = `1w`, относительные базы, `razvorot`, `ansambl`, `parametry`, `pribylnost` — ошибка загрузки | 14 passed |
| G7 | `krug --karta 1…12 --out <tmp>`; `cmp` с `docs/plany/kontr/pravila/`; `pytest tests/test_kontr_pr_k24_hesh.py -q` | `KRUG_<N>*.csv` кругов 1–12 побайтно; хэши прежних вариантов не меняются | карты 1–6: по 3 файла равны; 7–12: по 9 файлов равны; всего 72 равны, 0 различий; hesh: 1 passed (хэши всех вариантов карточек 1–12 = `hesh_varianta` таблиц) |
| G8 | `python3 -m pytest tests/test_kontr_pr_k24_vorota.py -q` | ворота и круг на синтетике с `1w` = прямой расчёт | 10 passed |
| G9 | `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider` | все зелёные (кроме тестов отчёта, если их красит K26) | 1285 passed, 13 failed — все 13 в `test_kontr_pr_k19_otchet.py` (7), `_k20_otchet.py` (3), `_k21_otchet.py` (3): `FileNotFoundError: нет SEMEJSTVA_OTCHETA.csv` из `otchet_semejstva.py` листа K26; тесты K24 — 89 passed |
| G10 | `git status --short` | только файлы владения; круг 13 и ворота на настоящих данных не запускались | изменены: `DVIZHOK.md`, `signaly.py`, `variant.py`; новые: `nedelya.py`, `GATES_K24.md`, `tests/kontr_pr_k24.py`, 8 `tests/test_kontr_pr_k24_*.py`; `otchet.py`, `otchet_semejstva.py`, `GATES_K26.md`, `OTCHET_FORMAT_K26.md`, `test_kontr_pr_k26_otchet.py` — лист K26; `moex_volatility/kontr/out/` — untracked до задания. Ворота и круг 13 не запускались; пробный вариант вне списка N — во временном каталоге |
