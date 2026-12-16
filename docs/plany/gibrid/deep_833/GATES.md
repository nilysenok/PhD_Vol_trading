# Гейты диагностического круга 833

G1. Контракт и независимая критика до анализа.
CHECK: git show HEAD:docs/plany/gibrid/kartochki/K836_krug833.md
EXPECT: карточка совпадает; конечные прогнозы переноса запрещены.
EVIDENCE: карточка и review833/CRITIQUE.md зафиксированы 1f34f26f8 до анализа.

G2. Независимые синтетические тождества и численная проверка.
CHECK: python3 -m models_v2.gl3v.gibrid.diagnostic833 --self-test
EXPECT: профиль, масштаб, synthetic FD/H, covariance PASS.
EVIDENCE: PASS; отдельная синтетика проверяющего также PASS.

G3. Полное воспроизведение фиксированных диагностик.
CHECK: python3 -m models_v2.gl3v.gibrid.diagnostic833 --check
EXPECT: все таблицы совпадают, исходные QLIKE-тождества до 1e-11.
EVIDENCE: PASS: 32208 профильных строк, 432 итогов; 8052 строк
производных, 108 итогов; 54 исходных тождества F/C.
Новых прогнозов либо конечной QLIKE переноса нет.

G4. Независимая сверка всех таблиц и источник по h.
CHECK: python3 docs/plany/gibrid/review_833/check.py
EXPECT: все числовые поля до 1e-11; свои S01 v_h/Y.
EVIDENCE: PASS, review_833/validation.json; конечный перенесённый
прогноз не строился ни основной, ни независимой реализацией.

G5. Воспроизведение читаемого научного отчёта.
CHECK: python3 -m models_v2.gl3v.gibrid.report833 --check
EXPECT: summary.csv и ANALIZ.md совпадают.
EVIDENCE: PASS. Исходная цель Г-006 не достигнута;
диагностика объясняет конкретный провал и не меняет модель.
