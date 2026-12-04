# GATES — S1/S2, этап 1 (К-001)

G1. Инвентаризация кода, сеток, параметров.
CHECK: `test -s docs/plany/kontr/inv/INV_KOD.md`
EXPECT: файл есть; код S1/S2, сетки, выбранные параметры, генератор напечатанных чисел — каждый факт со ссылкой файл:строка.
EVIDENCE: pending

G2. Прогнозы для B, C, D.
CHECK: `test -s docs/plany/kontr/inv/INV_PROGNOZY.md`
EXPECT: для B, C, D × S1, S2 — путь файла, sha256, горизонт, версия модели, диапазон дат.
EVIDENCE: pending

G3. Воспроизведение A (S1, S2).
CHECK: команда из `docs/plany/kontr/A/README.md`
EXPECT: таблица «показатель / напечатано / воспроизведено / расхождение / причина» — 6 показателей × 2 стратегии и корреляция; расхождение разложено по бумагам и годам.
EVIDENCE: pending

G4. Воспроизведение B, C, D на исходных прогнозах.
CHECK: команда из `docs/plany/kontr/BCD/README.md`
EXPECT: Шарпы B, C, D × 2 против напечатанных, расхождение и причина.
EVIDENCE: pending

G5. Одна команда пересчёта, вход — файл прогнозов.
CHECK: команда на исходном файле прогнозов
EXPECT: результат совпадает с G4 побитно; на чужом формате — отказ до записи.
EVIDENCE: pending

G6. Независимая проверка G3, G4, G5 (не автор, свой пересчёт).
CHECK: `test -s docs/plany/kontr/VERIFY_A.md && test -s docs/plany/kontr/VERIFY_BCD.md`
EXPECT: вердикт «воспроизведено» или перечень расхождений.
EVIDENCE: pending

G7. Отложенная выборка закрыта.
CHECK: тест с мутацией «граница снята»
EXPECT: ни один путь не читает строки с датой ≥ 2026-03-02; мутант ловится.
EVIDENCE: pending
