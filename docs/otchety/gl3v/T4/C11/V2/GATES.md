# GATES — Р7-ARH-V2 (arhitektor, гибрид h22, независимый подход В2), 30.11.2026

Каталог выхода: `docs/otchety/gl3v/T4/C11/V2/`. Запуск команд — из корня рабочей копии `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v`.
Диагностики — только dev (t⁺ ≤ 2021-12-31), числа — «потолок / просмотр» (71), (114).
Реестр: закрыто 9 из 11; ABANDON 2 (G4, G9 — CHECK с ошибкой, заменены G4b, G9b; первоначальный текст гейтов не переписан).

G1. Определение цели h22 установлено по коду (не меняется).
CHECK: `grep -n 'g\[f"y{h}"\] = by\["rv"\].shift(-h)' models_v2/gl3v/common/data.py`
EXPECT: строка найдена (y22 = RV строки бумаги d + 22, шкала О).
EVIDENCE: `74:        g[f"y{h}"] = by["rv"].shift(-h)`, rc 0 (30.11 17:2x).

G2. Кадр диагностики dev воспроизводит опубликованные М17 баз (HS22 0,4958; M22 0,5109) и не выходит за dev.
CHECK: `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -W ignore docs/otchety/gl3v/T4/C11/V2/diag/v2_d0_frame.py`
EXPECT: строка `OK d0`, М17 HS22 0.4958, M22 0.5109, `tp max <= 2021-12-31`.
EVIDENCE: `tp max 2021-12-30 <= 2021-12-31: True`; `М17 HS22 0.4958`; `М17 M22 0.5109`; `OK d0`; rc 0.

G3. Проверка сдвига (Д1) рыночных рядов, используемых в гипотезах (RVI, rv_IMOEX, рыночный фактор 17 бумаг).
CHECK: `grep -c "сдвиг" docs/otchety/gl3v/T4/C11/V2/diag/out/d1_shift.txt`
EXPECT: ≥ 3 строк; максимум корреляции на сдвиге 0 (последний известный день) у каждого ряда, иначе ряд исключён.
EVIDENCE: `6`; `grep -c "НЕ ПОСЛЕДНИЙ"` → `0`: все 6 проверок (rv_IMOEX, rv_RVI, rv_MOEXFN, rv_MOEXOG, close_RVI ×2) — экстремум при s = 0.

G4. Декомпозиция QLIKE h22 на уровень (рынок / бумага) и динамику по годам dev.
CHECK: `test -s docs/otchety/gl3v/T4/C11/V2/diag/out/d2_decomp.csv && grep -c "^20" docs/otchety/gl3v/T4/C11/V2/diag/out/d2_decomp.csv`
EXPECT: ≥ 5 строк лет (2017–2021) для каждого ряда.
EVIDENCE: `0`, rc 1 — CHECK ошибочен (строки CSV начинаются с имени ряда, а не с года).
ABANDON: G4 — ошибка в самой команде CHECK, не в результате; заменён G4b.

G4b. (замена G4, 30.11 17:3x) То же требование, исправленная команда.
CHECK: `grep -c "^HS22,20[12][0-9],\|^M22,20[12][0-9],\|^P5,20[12][0-9],\|^K,20[12][0-9]," docs/otchety/gl3v/T4/C11/V2/diag/out/d2_decomp.csv`
EXPECT: 20 (4 ряда × 5 лет).
EVIDENCE: `20`, rc 0.

G5. Объяснение ошибки уровня рыночным фактором (R² PIT-регрессии общей ошибки даты) и half-life по режимам.
CHECK: `grep -c "R2\|half" docs/otchety/gl3v/T4/C11/V2/diag/out/d3_market.txt`
EXPECT: ≥ 2.
EVIDENCE: `18`, rc 0.

G6. Потолки 2–4 гипотез (PIT, эмбарго 22, вложение) против HS22 и M22 с контролями.
CHECK: `grep -c "|" docs/otchety/gl3v/T4/C11/V2/diag/out/d4_hyp.txt`
EXPECT: ≥ 10 строк сравнения; каждая гипотеза имеет строку контроля.
EVIDENCE: `28`, rc 0; строк контролей (`плацебо|общий|d−252`) — 17. Остальные семейства: `d5_asym.txt` (7 вариантов), `d6_comp.txt` (17), `d7_mkt.txt` (8), `d8_stress.txt` (6), `d9_jensen.txt` (9) — у каждого есть строка плацебо d − 252.

G7. Архитектурный документ `ARH11_V2.md` со всеми разделами задания.
CHECK: `grep -c "^## " docs/otchety/gl3v/T4/C11/V2/ARH11_V2.md`
EXPECT: ≥ 8 разделов (определение цели, диагностика, гипотезы, отказы, мощность, лист кодеру, ❓, отступления).
EVIDENCE: `12`, rc 0.

G8. Карточка `C11_CARD_h22_V2.md`: формула, PIT, эмбарго 22, вложение, потолок, контроли, правило R1, MDE, мутанты, лист кодеру.
CHECK: `grep -c "Эмбарго\|эмбарго\|Вложение\|вложение\|MDE\|мутант\|Владение" docs/otchety/gl3v/T4/C11/V2/C11_CARD_h22_V2.md`
EXPECT: ≥ 5.
EVIDENCE: `11`, rc 0.

G9. Запреты: скрипты не читают full, `test_locked/`, `data/fwd*`, `.env`; сторож dev в каждом входе.
CHECK: `grep -n "test_locked\|fwd\|\.env\|\"full\"\|full_h22" docs/otchety/gl3v/T4/C11/V2/diag/*.py`
EXPECT: пусто (rc 1).
EVIDENCE: rc 0, две строки: `v2_common.py:3` — слова «test_locked не читаются» в описании модуля; `v2_common.py:15` — `os.environ` (шаблон `\.env` совпал с `.environ`). Ложные совпадения, чтения нет.
ABANDON: G9 — шаблон CHECK ловит описание и `os.environ`; заменён G9b.

G9b. (замена G9, 30.11 17:3x) То же требование, шаблоны путей и вызовов.
CHECK: `grep -n "test_locked/\|data/fwd\|dre_fwd\|\"\.env\"\|'\.env'\|load(\"full\"\|\"full\"\|full_h22" docs/otchety/gl3v/T4/C11/V2/diag/*.py`
EXPECT: пусто (rc 1); сторож dev — `v2_common.guard` на ключе, панели и состоянии (G2: `tp max ≤ 2021-12-31`).
EVIDENCE: пусто, rc 1.
