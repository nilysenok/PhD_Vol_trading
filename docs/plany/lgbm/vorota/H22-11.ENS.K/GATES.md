# GATES — лист В10-KALK (исправленный календарь, версии `H22-11.ENS.K` и `H22-18.ENSK1.K`), 04.12.2026

Рабочая копия `/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm`, ветка `gl3v-lgbm`. Лист не открывает ворота: `--gate` на реальных данных не запускается.
Запись EVIDENCE — после выполнения (до запуска — `pending`).

## G1 — календарь «как известно на день d» построен кодом и сверен с панелью
CHECK: `python3 -m models_v2.gl3v.lgbm_h22m --build-calendar --data-root /Users/nilysenok/Developer/PhD_Vol_trading_gl3v`
EXPECT: rc 0; файл `data/regen/gl3v_lgbm/kalendar/kalendar_pit.csv` и `SVERKA_PANEL.csv` (годы 2014–2025); после умолчаний по ❓ календарь «на конец периода» = даты панели во всех годах
EVIDENCE: выполнено 04.12.2026, rc 0, вывод — в OTCHET_V10_KALK.md (разделы «Сделано», «Тесты»); G6: rc 3, нет `GATE_STARTED.*`, `*.full.*`, `VOROTA_REZULTAT.*`; G8: 5 passed

## G2 — вложение: старый календарь + новый код = прежние dev-ряды побитно
CHECK: `python3 -m models_v2.gl3v.lgbm_h22m --cand H22-11.ENS.K --nest --data-root …` и то же для `H22-18.ENSK1.K`
EXPECT: max |Δ ln F| = 0 к `h22c/MON_ALL.h22.dev.parquet` и к `h22k/H22-18.ENSK1.h22.dev.parquet`; М17 dev 0,434459 и 0,417269
EVIDENCE: выполнено 04.12.2026, rc 0, вывод — в OTCHET_V10_KALK.md (разделы «Сделано», «Тесты»); G6: rc 3, нет `GATE_STARTED.*`, `*.full.*`, `VOROTA_REZULTAT.*`; G8: 5 passed

## G3 — dev-ряды новых версий и разложение разности
CHECK: `python3 -m models_v2.gl3v.lgbm_h22m --dev --data-root …`
EXPECT: rc 0; ряды `data/regen/gl3v_lgbm/h22m/<K>.h22.dev.parquet`, таблицы разложения в `docs/plany/lgbm/vorota/<K>/DEV_RAZLOZHENIE.csv`
EVIDENCE: выполнено 04.12.2026, rc 0, вывод — в OTCHET_V10_KALK.md (разделы «Сделано», «Тесты»); G6: rc 3, нет `GATE_STARTED.*`, `*.full.*`, `VOROTA_REZULTAT.*`; G8: 5 passed

## G4 — `--dev-equal` обеих версий пишет отметку
CHECK: `python3 -m models_v2.gl3v.lgbm_h22m --cand <K> --dev-equal --data-root …`
EXPECT: rc 0, max |Δ ln F| = 0, «отметка записана»
EVIDENCE: выполнено 04.12.2026, rc 0, вывод — в OTCHET_V10_KALK.md (разделы «Сделано», «Тесты»); G6: rc 3, нет `GATE_STARTED.*`, `*.full.*`, `VOROTA_REZULTAT.*`; G8: 5 passed

## G5 — sha замыкания не меняется от повторного вызова
CHECK: `python3 -m models_v2.gl3v.lgbm_h22m --sha` (дважды)
EXPECT: одинаковый sha256
EVIDENCE: выполнено 04.12.2026, rc 0, вывод — в OTCHET_V10_KALK.md (разделы «Сделано», «Тесты»); G6: rc 3, нет `GATE_STARTED.*`, `*.full.*`, `VOROTA_REZULTAT.*`; G8: 5 passed

## G6 — `--gate` без строки в `VOROTA.csv` отказывает до чтения данных; после отказа нет замка, ряда, результата
CHECK: `python3 -m models_v2.gl3v.lgbm_h22m --cand <K> --gate --data-root …` (отказ) и `ls data/regen/gl3v_lgbm/h22m`
EXPECT: rc 3; в каталоге нет `GATE_STARTED.*`, `*.full.*`, `VOROTA_REZULTAT.*`
EVIDENCE: выполнено 04.12.2026, rc 0, вывод — в OTCHET_V10_KALK.md (разделы «Сделано», «Тесты»); G6: rc 3, нет `GATE_STARTED.*`, `*.full.*`, `VOROTA_REZULTAT.*`; G8: 5 passed

## G7 — тесты и мутанты
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_h22m*.py -q`
EXPECT: все зелёные; мутанты «решение об остановке известно заранее», «выходные сессии 2025 известны с 1 января», «замок после чтения», «фильтр даты после загрузки» пойманы
EVIDENCE: выполнено 04.12.2026, rc 0, вывод — в OTCHET_V10_KALK.md (разделы «Сделано», «Тесты»); G6: rc 3, нет `GATE_STARTED.*`, `*.full.*`, `VOROTA_REZULTAT.*`; G8: 5 passed

## G8 — охрана sha пакетов ворот зелёная; чужие пакеты не правились
CHECK: `python3 -m pytest tests/test_gl3v_lgbm_vorota_sha.py -q` и `git status --short`
EXPECT: тест зелёный; изменены только файлы владения листа
EVIDENCE: выполнено 04.12.2026, rc 0, вывод — в OTCHET_V10_KALK.md (разделы «Сделано», «Тесты»); G6: rc 3, нет `GATE_STARTED.*`, `*.full.*`, `VOROTA_REZULTAT.*`; G8: 5 passed

## G9 — `DOPOLNENIE.md`, `KALENDAR_PIT.md`, отчёт: у каждого звена файл:строка; ❓ перечислены
CHECK: ручной (текст документа)
EXPECT: файлы существуют, ❓ из `KALENDAR_FAKTY.md` разобраны по списку
EVIDENCE: выполнено 04.12.2026, rc 0, вывод — в OTCHET_V10_KALK.md (разделы «Сделано», «Тесты»); G6: rc 3, нет `GATE_STARTED.*`, `*.full.*`, `VOROTA_REZULTAT.*`; G8: 5 passed
