# Задание T4 — эталон «хэш до листа» в тестах K25 и K27 — 06.12.2026 23:47

Копия: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Не коммитить. Роль — тестировщик: код `moex_volatility/` не править.

## Причина (воспроизведена)
`python3 -m pytest tests/test_kontr_pr_k25_oshibki.py -q -p no:cacheprovider` → `test_hesh_kartochek_bez_rang_raven_prezhnemu` падает на `Q01.json`. Тест сверяет хэш каждой карточки без `rang` с эталоном «хэш до K25» (`hesh_do_k25`, строится из `asdict`). Автор листа K27 добавил в эталон строку `d[sid].pop("razryv_div", None)` — она убирает блок `razryv_div` всегда, в том числе когда он задан. После появления карточек Q01–Q14 (блок задан) эталон «до K25» для них не определён, и сравнение падает. Ошибка — в тесте (область применения эталона), не в движке: хэши прежних карточек и таблицы кругов 1–14 равны (регресс дирижёра, 90 файлов побайтно).

## Что сделать
1. `tests/test_kontr_pr_k25_oshibki.py`: эталон «до K25» применяется только к карточкам, у которых **все блоки, появившиеся с K25 и позже, равны `null`** (сейчас это `rang`, `razryv_div`; лист K28 добавит ещё два — `nochnoj`, `razryv_otkr`). Сделай правило общим: ключи набора правил, которых не было до K25, со значением `None` из эталона убираются; карточка, у которой хотя бы один такой ключ не `None`, из этой сверки исключается (как уже исключаются карточки с `rang`). Список «ключей до K25» зафиксируй в тесте явным перечнем (возьми из поля `Pravila` на коммите до K25 — `git show 691ffa985:moex_volatility/kontr/pravila/variant.py`), чтобы новый лист не ломал тест.
2. Проверь, нет ли такой же конструкции в `tests/test_kontr_pr_k27_*.py` (эталон «хэш до K27» через `asdict`) и в `tests/test_kontr_pr_k24_hesh.py`, `tests/test_kontr_pr_k21_hesh.py`; если есть и она сломается от нового ключа со значением `null` — приведи к тому же правилу. Проверка: временно (в памяти, monkeypatch в отдельном пробном скрипте в scratchpad, не в репозитории) добавь в `asdict` фиктивный ключ `novyj_blok = None` и убедись, что сверки не падают.
3. Ни один `assert` не удалять; число проверяемых карточек не должно уменьшиться для карточек кругов 1–14 без новых блоков (покажи число проверенных карточек до и после).

## Владение
`tests/test_kontr_pr_k25_oshibki.py`, при необходимости `tests/test_kontr_pr_k27_oshibki.py`, `tests/test_kontr_pr_k24_hesh.py`, `tests/test_kontr_pr_k21_hesh.py` и их помощники `tests/kontr_pr_k2*.py`; `docs/plany/kontr/GATES_T4.md`.

## Гейты
G1 `python3 -m pytest tests/test_kontr_pr_*.py -q -p no:cacheprovider` — зелёный целиком (число passed — в отчёт); G2 сверка «хэш до K25» покрывает все карточки без новых блоков (число до и после); G3 пробный фиктивный ключ `None` сверок не ломает; G4 `git status --short moex_volatility` пуст (кроме неотслеживаемого `out/`).

## Запрещено
Править код и таблицы; heredoc / `cat >` / `sed -i` / `tee` / `python -c` с записью (только Write/Edit; пробный скрипт — в `/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/7977fdfb-8586-44f7-a284-df7086de00a3/scratchpad/t4/`); читать `moex_volatility/kontr/out/pravila/vorota/`; `.env`; сеть. Красные `tests/test_gl3v_*` — чужой блок.

## Отчёт
≤ 200 слов: что изменено, выводы команд гейтов, «закрыто N из 4».
