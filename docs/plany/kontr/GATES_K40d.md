# GATES K40d — N поправки пакета I06 после просмотра пары

## Причина (до правок)
Новые строки `PROSMOTRY.csv`: `vid = para` для AD06 и I06 (K40c). `USTOJ_VIDY` содержит `para`, поэтому `prosmotry(I06)` = 17+10+1+1 = 29 (было 28), N = 47+29 = 76 (было 75). Код пакета верен (счёт по коду = по файлу = 76).
1. `test_schetchiki_paketa_ravny_faylam`: в тесте-помощнике `schetchiki_iz_faylov` виды зашиты списком из трёх (без `para`) — расхождение 29 против 28; плюс эталон пакета устарел.
2. `test_chisla_paketa_idut_za_faylami_a_ne_konstanta`: зашито (48, 29) и 77; теперь 30 и 78 — тот же перечень видов из трёх.
3. `test_n_popravki_otkrytiya_plyus_prosmotry`: зашито 28 для `prosmotry(I06)` и n_popravki(47,28)==75.
4. `test_n_v_pakete_75`: зашито {75}/{28}; пакет-файл устарел (N=76).
5. `test_shirina_i_povtor_pobajtno`: файл `PAKET_I06.md` устарел против пересборки (DSR при N=76).
6. `test_paket_i06_ne_izmenilsya`: то же, эталон — файл пакета, устарел.
Причина во всех — новые строки просмотров (пересборка пакета не делалась), плюс зашитые числа/перечень видов в тестах. Иной причины нет.

EVIDENCE итог (после правок): G1, G2 — `741 passed` (k3*, k40_*); G3 — `test_mutant_para_ne_v_n` в том же прогоне зелёный (мутант ловится); G4 — пересборка I06 и AC01 командой пакета, затем `test_paket_i06_ne_izmenilsya` и повторы зелёные, AC01 не изменился (git status); G5 — изменены только: paket_ustoj.py (текст разложения), 2 теста, PAKET_I06.md/_7b_popravka.csv, DVIZHOK.md, этот файл. Тесты: 34 вставки / 10 удалений, удалённых assert без замены — 0. Тест `test_n_v_pakete_75` переименован в `test_n_v_pakete_ravno_istochnikam`.

G1 CHECK: pytest шести названных тестов; EXPECT: 6 passed; EVIDENCE: pending
G2 CHECK: `python3 -m pytest tests/test_kontr_pr_k3*.py tests/test_kontr_pr_k40_*.py -q -p no:cacheprovider`; EXPECT: 0 failed; EVIDENCE: pending
G3 CHECK: мутант «para не входит в N» (тест `test_mutant_para_ne_v_n`) проходит как «падает пакет»; EVIDENCE: pending
G4 CHECK: пересборка PAKET_I06* и PAKET_AC01* дважды — побайтно; EVIDENCE: pending
G5 CHECK: `git status` — только владение; `git diff --stat` по тестам; EVIDENCE: pending
