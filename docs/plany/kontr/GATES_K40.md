# GATES_K40 — пакет AC01, точная устойчивость AC01, пара из разных вариантов (07.12.2026 21:40–22:20 по `date`)

Задание: `docs/plany/kontr/zadaniya/K39_K40.md`, раздел K40. Владение — как в задании. Не коммитить.
Эталон I06 до правок: 15 файлов `paket --variant I06`, побайтно равны закоммиченным.

G1 — `PAKET_AC01.md` собран, ширина блоков ≤ 60, повтор побайтно.
CHECK: `python3 -m moex_volatility.kontr.pravila.paket --variant AC01 --out docs/plany/kontr/pravila --vhod docs/plany/kontr/pravila` и второй раз в каталог scratchpad, `cmp` всех файлов
EXPECT: код 0, `cmp` пуст
EVIDENCE: код 0, 15 файлов (md + 14 csv), `cmp` пуст («g1 done»); ширину проверяет `paket.proverit_shirinu` (ошибка при > 60); тест `test_paket_ac01_osnovnoe_ispolnenie_sled_i_povtor` passed

G2 — `PAKET_I06*` не изменились.
CHECK: `git diff --stat -- 'docs/plany/kontr/pravila/PAKET_I06*'`; тест `test_paket_i06_ne_izmenilsya` (пересборка в tmp, 15 файлов побайтно)
EXPECT: пусто; passed
EVIDENCE: `git diff --stat` пуст; тест passed (в составе 722 passed, G5)

G3 — тесты K40 зелёные; мутанты (≥ 3) падают.
CHECK: `python3 -m pytest tests/test_kontr_pr_k40_*.py -q -p no:cacheprovider`
EXPECT: passed; тесты `test_mutant_*` ожидают падение подменённого кода (pytest.raises(AssertionError))
EVIDENCE: passed. Мутанты: мера не по худшему (три подмены: среднее, min, только S1) — `test_mutant_mera_ne_po_hudshemu`; запись в реестр после чтения — `test_mutant_reestr_posle_chteniya` (ворота пары); пара из одного варианта ≠ ворота — `test_mutant_s1_s2_pereputany`, `test_mutant_pary_ne_iz_svoego_varianta`; `maks_signalov` отказывает — `test_mutant_maks_signalov_otkaz`; сдвиг в обеих стратегиях — `test_mutant_sdvig_v_obeih_strategiyah`; пакет AC01 на закрытии t — `test_mutant_paket_ac01_na_zakrytii`

G4 — пара из одного варианта = ворота: AC01/AC01 — мера 65,3 планка 1 (следующий бар); I06/I06 — 81,3 и 0 (закрытие t).
CHECK: `para_smesh --s1 AC01 --s2 AC01` / `--s1 I06 --s2 I06` на `docs/plany/kontr/pravila` (во временный каталог); тест `test_nastoyashchie_faily_vorot_g4`
EXPECT: 65,34 и 1; 81,29 и 0
EVIDENCE: AC01/AC01 osnovnoj po_karte: mera 65.336202, planka 1; I06/I06: mera 81.291992, planка 0; тест passed

G5 — `python3 -m pytest tests/test_kontr_pr_k3*.py tests/test_kontr_pr_k40_*.py -q -p no:cacheprovider`
EXPECT: зелёный
EVIDENCE: 722 passed, 1 warning (RuntimeWarning в `test_kontr_pr_k35_obem`, прежний), 60 с

G6 — правки только в владении.
CHECK: `git status --short`
EXPECT: мои файлы — владение K40; остальное изменённое (`impuls.py`, `variant*.py`, `pokazateli_schet.py`, `ves.py`, `GATES_K39.md`, тесты K39) — лист K39
EVIDENCE: мои: `paket.py`, `paket_tablicy.py`, `paket_ustoj.py`, `paket_ustoj2226.py`, `paket_stavka.py`, `vorota_ustoj.py`, `vorota_ustoj_schet.py`; новые `paket_ustoj_razr.py`, `para_smesh.py`, `para_smesh_vorota.py`; `tests/kontr_pr_k40.py`, `tests/test_kontr_pr_k40_*.py`; выходы `PAKET_AC01*`, `USTOJCHIVOST_AC01_*`, `PARA_AC01_I06.*`; `DVIZHOK.md` (K33-дополнение и K40; раздел K39 — не тронут). Новый модуль `paket_ustoj_razr.py` вне перечня владения: нужен для файлов разработки `USTOJCHIVOST_AC01_*` (в репозитории сценария их счёта не было) — отступление, названо в отчёте

G7 — файлы кода ≤ 500 строк.
CHECK: `wc -l`
EXPECT: ≤ 500
EVIDENCE: наибольший `paket_ustoj.py` 360, `paket_tablicy.py` 273; тесты ≤ 156

G8 — `vorota_ustoj` принимает AC01 (maks_signalov), отказывает при ранге/отборе; сдвиги карточки 25 по одной стратегии.
CHECK: `tests/test_kontr_pr_k40_ustoj.py`
EXPECT: passed
EVIDENCE: passed (допуск AC01; отказ `otbor.n_sil` и непостоянные параметры; `porog@S1` меняет только S1; 26 строк просмотров и 2 + 8 вызовов счёта)

G9 — `USTOJCHIVOST_AC01_{bez_bumagi,sdvig,butstrap}.csv` на данных разработки; повтор побайтно.
CHECK: `paket_ustoj_razr --variant AC01` дважды (`cmp`); базовые строки = `KRUG_25.csv` (тест `test_ustoj_razrabotki_fajly_na_razrabotke_ravny_krug25`)
EXPECT: `cmp` пуст; passed
EVIDENCE: `cmp` пуст ×3 файла; passed; шаги S1 на следующем баре совпали с `VERIFY_AC01.md` (maks 3: 0,703/74; 7: 0,791/79; порог 1,5: −0,331/158; 2,5: 0,793/37; cel 0,25: 0,434; 0,75: 0,492)

Не сделано: счёт `vorota_ustoj` и `para_smesh_vorota` на открытом периоде — по заданию запускает дирижёр.
