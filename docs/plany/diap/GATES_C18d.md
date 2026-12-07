# GATES — Ц18д, проводка портфеля в `c_dvizhok.py` и сквозные тесты (круг 13), kodir, 07.12.2026

Задание: `docs/plany/diap/zadaniya/C18_kod.md`; контракт — `C_KONTRAKT_DOP6.md` (разделы 2, 7). Владение: `scripts/diap/c_dvizhok.py`,
`tests/diap/test_c_c13_skvoz.py`, этот файл. Каждая команда — из корня копии. Гейты записаны до прогона; EVIDENCE — итоговый вывод.

## G1 — сквозные тесты листа
CHECK: python3 -m pytest tests/diap/test_c_c13_skvoz.py -q
EXPECT: все passed, 0 failed
EVIDENCE: `23 passed in 5.59s`

## G2 — прежние тесты `test_c_` зелёные (вместе с листами б, в)
CHECK: python3 -m pytest tests/diap -q -k test_c_
EXPECT: 0 failed
EVIDENCE: `1486 passed, 1088 deselected in 106.01s`

## G3 — мутации пойманы (комиссия по участникам; комиссия дважды; вес не применён; журнал не из сделок участников; участники с `razmer` варианта; плечо по участникам)
CHECK: python3 <scratchpad>/c18d_mut.py (копия `scripts/diap` в `<scratchpad>/c18d_<имя>/`, правка одной строки, `C_DIAP_SKRIPTY=<копия> pytest test_c_c13_skvoz.py`)
EXPECT: в каждой копии ≥ 1 failed; на оригинале 0 failed
EVIDENCE: пойманы 6 из 6 (kom_po_uchastnikam, kom_dvazhdy, ves_ne_primenen, zhurnal_ne_uchastnikov, razmer_uchastnikov, plecho_po_uchastnikam — в каждой `1 failed`); оригинал — G1. Оговорки: «журнал — серия суммарной позиции» подложен как «журнал только первого участника» (серии в коде нет); «комиссия по участникам» подложена как вычет `vzaimozachet` из `net` первого дня.

## G4 — без поля `portfel` — побитно прежнее (HEAD против рабочего дерева, настоящие данные разработки)
CHECK: python3 <scratchpad>/c18d_stare.py <HEAD c_dvizhok.py> — `poschitat` № 803 (C11), № 708 (C10), 1201: `dni`, `sdelki`, `pozicii`, `hash`, ключи `sluzhebnoe`
EXPECT: равны побитно
EVIDENCE: три варианта — `True`, служебное то же

## G5 — сквозной счёт на настоящих данных разработки (`zagruzit("razrabotka", "M10")` → `poschitat`, без записи в реестр)
CHECK: python3 <scratchpad>/c18d_skvoz_real.py
EXPECT: 1202 — Шарп R ≈ 2,46; 1305 — ≈ 2,98; позиция = Σ одиночных / K побитно; один участник с долей 1 = одиночное описание побитно
EVIDENCE: 1202: Шарп R 2,4641, доходность 2,7015 %, просадка −4,085 %, входов 1 079 (бумаго-входы), сделок участников 8 170 = журнал; 1305: 2,9764, 3,8252 %, −4,4687 %, 2 377, 12 138 = журнал; позиции — побитно; 1201 через `slozhit` из одного участника — побитно; `Σ net − Σ net участников/K` ≈ 1e-15 (взаимозачёта нет: −9e-17)

## G6 — размеры, синтаксис
CHECK: wc -l scripts/diap/c_dvizhok.py tests/diap/test_c_c13_skvoz.py; python3 -m py_compile обоих
EXPECT: ≤ 500 строк; функции ≤ 60
EVIDENCE: `282` и `297` строк; py_compile — ок; `poschitat` ≈ 45 строк
