# GATES — M8b: отчёт владельцу (прямой ответ, итог на страницу, приложение), kodir, 05.12.2026 (начато 08:36)

Копия `PhD_Vol_trading_gl3v_diap`, ветка `gl3-v-diap`. Задание — `zadaniya/M8b_otchet_itog.md`. Таблицы M8a (круг 4, `sharpe_obratnye_vol`) и M8c (`m_ustojch_sdelki.csv`, `torgovala`, `izmenil`) могут появиться позже: сборщик работает и без них (явная строка «ещё не посчитано»).

## G1 — три файла собираются, сверка ловит расхождение, запись в журнал после сборки сверку не ломает
CHECK: `python3 scripts/diap/m_otchet.py && python3 scripts/diap/m_otchet.py --check`
EXPECT: код 0; три файла (`ITOG_CHESTNYJ.md`, `OTCHET_CHESTNYJ.md`, `OTCHET_CHESTNYJ_prilozhenie.md`); `OK`; тест дописывания строки в конец копии журнала — `OK`
EVIDENCE: 05.12 после последней пересборки: «записан …ITOG_CHESTNYJ.md / …OTCHET_CHESTNYJ.md / …OTCHET_CHESTNYJ_prilozhenie.md», затем `--check` → `OK`, rc=0. Дописывание в журнал: `tests/diap/test_m_itog.py::test_p12_zapis_v_zhurnal_posle_sborki_ne_lomaet_check` passed (правка цитаты → код 1).

## G2 — 14 пунктов задания: замечание → правка → тест (таблица в `M8b_OTCHET.md`)
CHECK: `grep -c "^| [0-9]* |" docs/plany/diap/M8b_OTCHET.md`
EXPECT: 14
EVIDENCE: 14

## G3 — тесты и мутации
CHECK: `python3 -m pytest tests/diap -q -k "test_m_otchet or test_m_itog"`
EXPECT: passed, 0 failed; мутации ловятся: прямой ответ не из данных; «по существу» считает все варианты; «формально» без порога; неторгующие бумаги в счёте устойчивости
EVIDENCE: `120 passed, 672 deselected in 2.08s`; мутации (`-k "mutaciya or test_p12 or neторг or sdvigi_bez"`): `39 passed` — все четыре названные мутации ловятся (тесты `test_p1_mutaciya_otvet_ne_iz_dannyh_lovitsya`, `test_p2_mutaciya_po_susch_schitaet_vse_varianty_lovitsya`, `test_p1_mutaciya_formalno_porog_ne_primenen_lovitsya`, `test_p4_neторговавшие_бумаги_не_в_счёте_и_мутация_ловится`).

## G4 — длина и язык
CHECK: `wc -l` итога и основного; `grep` внутренних меток (E1, V1, К\d, prostoj, `sharpe_`) в итоге и основном
EXPECT: итог ≤ 60, основной ≤ 350; меток 0
EVIDENCE: `wc -l`: ITOG 45, OTCHET 348, приложение 679; grep меток (`\b[EV]\d\b|К\d+\b|prostoj|тест не смотрели|без взгляда на (тест|2022)|`имя_в_кавычках`|sharpe_…`) в итоге и основном — пусто; тот же шаблон в тестах `test_p11_net_vnutrennih_metok_*`, `test_real_dliny_i_yazyk`.

## G5 — 12 случайных чисел итога и основного отчёта сверены с таблицами
CHECK: РУЧНОЙ — выборка и сверка скриптом по csv (команды в отчёте)
EXPECT: 12 из 12 совпали
EVIDENCE: сверено по `tables/m_krug2_varianty.csv`, `m_krug3_varianty.csv`, `l7_svod.csv`, `m_ustojch_sdelki.csv`: для шести вариантов таблицы владельца (S5 № 209, 318, 213; S6 № 307, 315, 316) все 7 показателей × 6 = 42 числа совпали (напр. Шарп 0,171 / 0,075 / −0,022 / −0,038; экспозиция 0,18 / 0,07; мера 89,1 % / 97,8 %); «честный сейчас» 0,205, −0,350, −0,344 — `l7_svod.csv`; доля одной сделки 76,8 % и 93,2 % — `m_ustojch_sdelki.csv`. 12 из 12 (и больше).

## G6 — вне владения ничего не изменено
CHECK: `git status --short -uall`
EXPECT: только файлы владения M8b
EVIDENCE: мои файлы: `scripts/diap/m_otchet*.py`, `m_itog*.py`, `tests/diap/test_m_otchet*.py`, `test_m_itog.py`, три отчёта, `rychagi_vladelca.csv`, `razvedka_do_testa.csv`, `M8b_OTCHET.md`, `GATES_M8b.md`. Остальные изменённые (`m_krug*.py`, `m_proverka.py`, `m_ustojch*.py`, `tests/diap/test_m_krug*`, `test_m_ustojch*`, таблицы `m_ustojch_*`) — M8a/M8c, мной не тронуты; `OTCHET_A.md`, `.claude/` не тронуты.

## ABANDON
(нет)

## Реестр
закрыто 6 из 6; ABANDON: 0; pending: 0. Не сделано по заданию (не гейт): подпись шага 28.02.2022 — владение L14; таблица «по 17 тикерам» для выбранных по 2018–2021 — нет строк в источнике (см. `M8b_OTCHET.md`).
