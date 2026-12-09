# Задание K62b — убрать дубль K62 (ошибка дирижёра) (время записи — в коммите)

Копия: `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_kontr`, ветка `gl3-v-kontr`. Не коммитить. Запись — только Write/Edit. Правила: `/Users/nilysenok/Developer/PhD_Vol_trading/.claude/rules/polnota.md`.

## Причина
Ошибка дирижёра: лист K62 заказал режим `vorota --para`, хотя штатный режим уже есть — `moex_volatility/kontr/pravila/para_smesh_vorota.py` (K40): он пишет строку просмотра в `PROSMOTRY.csv` до чтения данных и выдаёт `PARA_<s1>_<s2>_korr_2226.csv`, который читает `para_smesh`. Режим K62 читает открытый период без записи просмотра — второй путь не нужен (`pravki.md` п. 10) и обходит учёт просмотров.

## Что сделать
1. Вернуть в состояние последнего коммита (`git show HEAD:<путь>` — образец; правкой Edit/Write, не `git checkout`): `moex_volatility/kontr/pravila/vorota.py`, `moex_volatility/kontr/pravila/para_smesh.py`, `docs/plany/kontr/pravila/DVIZHOK.md` (убрать «Дополнение K62»). Проверка: `git diff --stat HEAD -- <эти три пути>` пуст.
2. Удалить не входящие в git файлы листа K62: `moex_volatility/kontr/pravila/vorota_para.py`, `tests/test_kontr_pr_k62_para_korr.py`, `docs/plany/kontr/pravila/VOROTA_PARA_AV07_AX02.csv`, `docs/plany/kontr/GATES_K62.md`. Файл `docs/plany/kontr/pravila/VOROTA_PARY_REESTR.csv` **не удалять** — перенести как есть в `docs/plany/kontr/arhiv_k62/VOROTA_PARY_REESTR.csv` (запись о двух чтениях открытого периода), рядом — `PRICHINA.md` в три строки (что это, почему убрано, ссылка на это задание).
3. Проверить, что штатный режим принимает сборки: `python3 -m moex_volatility.kontr.pravila.para_smesh_vorota --s1 AV07 --s2 AX02 --out docs/plany/kontr/pravila` — **запустить один раз** (чтение открытого периода разрешено этой командой; строки просмотра допишутся сами). Если падает — стоп, причина в отчёт, код не править. Сверка: корреляция по торговому ряду при исполнениях по карточкам должна совпасть с числом K62 (0,8663 и 0,8647); расхождение — в отчёт числом.
4. Затем `python3 -m moex_volatility.kontr.pravila.para_smesh --s1 AV07 --s2 AX02 --out docs/plany/kontr/pravila` и то же с `--luchshaya`.
5. Прогнать `python3 -m pytest tests/test_kontr_pr_k4*.py -q -p no:cacheprovider`; красные — назвать с текстом утверждения; тесты не править.

Владение: перечисленные пути; `docs/plany/kontr/pravila/PARA_AV07_AX02*`, `PARA_LUCHSHAYA.md`, `PROSMOTRY.csv` (пишет сценарий). Отчёт ≤ 120 слов: сделано / не сделано / проверено / отступления; число строк, добавленных в `PROSMOTRY.csv`.
