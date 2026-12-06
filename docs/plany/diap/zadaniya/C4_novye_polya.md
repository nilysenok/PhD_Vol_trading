# Ц4. Три новых поля варианта: `derzhat_dnej`, `filtr_shirina`, `razmer` — kodir, 06.12.2026 16:50

Ориентир: ~20 мин · ≤ 3 процессов. Общие правила — `docs/plany/diap/zadaniya/_obshchee_C.md`; контракт — `docs/plany/diap/C_KONTRAKT.md` (прочитать целиком; **раздел 8 «Дополнение v1.1» — предмет листа**); отчёты авторов — `C2a_OTCHET.md`, `C2b_OTCHET.md`.

## Цель
Движок принимает три новых поля описания варианта ровно по разделу 8 контракта; все прежние тесты зелёные; новые тесты Т4.1–Т4.5 с мутациями.

## Сделать
1. `c_variant.py`: поля, умолчания, проверки (`derzhat_dnej` без `perenos=true` — `OtkazVarianta`; в `kandidaty`: `filtr_shirina` разрешён как поле входа, `derzhat_dnej` — как поле выхода, `razmer` запрещён).
2. `c_ispolnenie.py` (ядро): выход по `derzhat_dnej`; множитель `razmer`.
3. `c_signaly.py` и/или `c_dvizhok.py`: `filtr_shirina` (счёт по сетке времени между бумагами — там, где есть события всех бумаг; причинность: бары позже t не участвуют).
4. Тесты Т4.1–Т4.5 (раздел 8) — в `tests/diap/test_c_c4.py`; каждая мутация подложена в копии и поймана (таблица в отчёте).
5. Гигиена: `tests/diap/test_c_dvizhok.py`, тест `test_poryadok_vybor_dopusk_top_n` оставляет подмены в `sys.modules` (замечание Ц2а и Ц3) — исправить так, чтобы после теста `sys.modules` был прежним (смысл проверки не менять и не ослаблять).
6. Проверка на настоящем рынке разработки (`c_dannye.zagruzit("razrabotka", "H1")` и `"M10"`; период проверки не читать): описание S5 `{"strategiya":"S5","rezhim":"proboj","storony":"long","urovni":["R2"],"perenos":true,"derzhat_dnej":1,"vyhod_uroven":false}` на H1 и M10, и S6 `{"strategiya":"S6","rezhim":"proboj","storony":"long","vwap":"den","otkl_atr":0.5,"perenos":true,"derzhat_dnej":1,"vyhod_uroven":false}` — вывести время счёта, число сделок, распределение причин выхода и долю сделок длиной ровно «день входа + 1 день». Показателей качества не выводить и не обсуждать (их считает прогон карточки).

## Владение
`scripts/diap/c_variant.py`, `c_signaly.py`, `c_ispolnenie.py`, `c_otbor.py`, `c_dvizhok.py`; `tests/diap/test_c_c4.py` (новый), `tests/diap/test_c_dvizhok.py` (только п. 5), прежние тесты Ц2 — только если новое поле требует дополнить перечень полей (не ослаблять; каждую правку прежнего теста — строкой в отчёте); `docs/plany/diap/GATES_C4.md`, `docs/plany/diap/C4_OTCHET.md`. Файлы Ц1 и Ц3 не менять (нашёл ошибку — описать).

## Гейты
G1 `python3 -m pytest tests/diap -q -k test_c_` → 0 failed, число тестов ≥ 379 + новые; G2 таблица мутаций Т4.1–Т4.5: все «упал: да»; G3 прогон п. 6: максимум даты ≤ 30.12.2021, время H1 ≤ 1 с и M10 ≤ 5 с на вариант после прогрева; G4 файлы ≤ 500 строк, функции ≤ 60; G5 `python3 -m pytest tests/diap/test_c_dvizhok.py tests/diap/test_c_integr.py tests/diap/test_c_ispolnenie.py -q` в одном процессе в любом порядке (и с `-p no:randomly`, и в обратном порядке файлов) → 0 failed.

## Формат ответа
По `_obshchee_C.md`; первой строкой «готово» или «передача».
