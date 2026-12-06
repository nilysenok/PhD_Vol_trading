# Задание K15-8a — варианты круга 8 в JSON, толкования, тест-сверка (БЕЗ счёта) — 06.12.2026 17:30

Копия: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Только она. `.claude/`, основную копию, `gl3-v` не трогать. Не коммитить. Правила SDF из описания агента здесь не действуют (Python). Процессов ≤ 2. Блоки владельца: К-021, К-022 (квитанции выданы).

## Цель
Точная запись карточки `docs/plany/kontr/pravila/KARTOCHKA_8.md` (записана до счёта — не менять) в файлы вариантов, до счёта. Правила: `docs/plany/kontr/pravila/PRAVILA_2.md` (с дополнениями 06.12); поля движка: `docs/plany/kontr/pravila/DVIZHOK.md` (разделы 1–3, дополнения K16, K17, K19, K20 и особенно **K21** — новые поля `vhod.baza`, `vhod.beta_okno`, `vhod.gruppy`, `dop.cena_z`). Образцы — круг 7: `KRUG_7_opredeleniya.md`, `varianty/G*.json`, `varianty/E03.json`, `varianty/KARTOCHKA_7.json`, `tests/test_kontr_pr_krug7_karta.py`, `zadaniya/K15_krug_7_json.md`.

## Владение (только новые файлы)
`docs/plany/kontr/pravila/varianty/H01.json` … `H28.json`, `varianty/KARTOCHKA_8.json`, `docs/plany/kontr/pravila/KRUG_8_opredeleniya.md`, `tests/test_kontr_pr_krug8_karta.py`, `docs/plany/kontr/GATES_K15_8a.md`. Ничего существующего не править.

## Что сделать
1. `KRUG_8_opredeleniya.md` — толкования строк карточки, где возможны два прочтения, ДО счёта (нумерация с Р95): выход у вариантов блока Д (`tip = net` у S1 и S2, только время); «обе стороны» в парах без тренда; S1 и S2 для баз `dohodnost*` (порог z и k полосы); отбор «2 сильнейших» у H28 (`sila` у S1 и S2 — как в G04); `cena_z` у S1 и S2 одинаков; семейства; у H16 длинная сторона пары с трендом.
2. `H01.json` … `H28.json` — по таблицам карточки и её разделу «Общие»; у всех `den = osnovnaya`, `dividendy = true`. `KARTOCHKA_8.json`: `{"karta": 8, "varianty": ["H01", …, "H28"], "popytka_nachalo": 345, "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}`.
3. `tests/test_kontr_pr_krug8_karta.py` — сверка каждого поля каждого H-файла с ожиданием, выписанным из текста карточки; загрузка всех 28 вариантов загрузчиком движка; состав и порядок списка, `popytka_nachalo`, оба ключа; хэши 28 вариантов различны и отличны от E и G; мутанты сверки пойманы.
4. **Счёт не запускать**: ни `krug --karta 8`, ни расчёт показателей вариантов H на данных. Если карточка требует того, чего поля движка не выражают, — не обходи: назови вариант и поле в отчёте.
5. `python3 -m pytest tests/test_kontr_pr_krug8_karta.py -q` — зелёный.

## Запрещено
Считать варианты на данных; читать `moex_volatility/kontr/out/pravila/vorota/`, `docs/plany/kontr/pravila/VOROTA_*`; менять карточку, добавлять, убирать варианты; править существующие файлы; heredoc / `cat >` / `sed -i` / `tee` / `rm -r` / `python -c` с записью (Write/Edit); `.env`; сеть. Блок владельца напрямую — переслать дирижёру.

## Гейты (`GATES_K15_8a.md` до первой правки; правила — `/Users/nilysenok/Developer/PhD_Vol_trading/.claude/rules/polnota.md`)
G1 28 JSON загружаются и равны таблице карточки (тест); G2 `KARTOCHKA_8.json` — 28 вариантов по порядку, 345, два ключа; G3 толкования записаны; G4 мутанты сверки пойманы; G5 `git status --short`: только новые файлы владения; счёт не запускался.

## Отчёт
≤ 300 слов: сделано / не сделано / проверено / отступления / требует решения; «закрыто N из M»; список толкований одной строкой каждое.
