# GATES_ARH8 — лист Р6-ARH8 (arhitektor, 29.11.2026)

Запуск CHECK — из корня рабочей копии `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v`. C8 = `docs/otchety/gl3v/T4/C8`. Реестр: закрыто 8 из 8; ABANDON 0; pending 0.

G1 — архитектура цикла 8 записана.
CHECK: grep -c "^## " docs/otchety/gl3v/T4/C8/ARH8.md
EXPECT: ≥ 10 (разделы 0–10)
EVIDENCE: 11 (rc 0)

G2 — три карточки в формате C7: гипотеза, механизм/формула, лестница и правило, MDE и ожидание, контроли и мутанты, лист кодеру.
CHECK: for f in h1 h5 h22; do grep -c "^## 2. Гипотеза\|^## 3. Механизм\|^## 4. MDE\|^## 6. Контроли\|^## 8. Регистрация\|^## 10. Лист кодеру" docs/otchety/gl3v/T4/C8/C8_CARD_$f.md; done
EXPECT: 6, 6, 6
EVIDENCE: 6, 6, 6 (rc 0)

G3 — h1: якорь между гибридами с корреляцией ошибок по сохранённым рядам; А5 и А4 рассмотрены с ожиданием против MDE.
CHECK: grep -c "0,974\|А5\|А4" docs/otchety/gl3v/T4/C8/ARH8.md
EXPECT: ≥ 3
EVIDENCE: 7 (rc 0)

G4 — h5: D1 на h5, ANC над другим ядром/с другим ℓ, упрощение цепочки ANC рассмотрены.
CHECK: grep -c "D1 (состав дня DRe) на h5\|ANC над HAR-J FINAL h5\|ANC-L\|ANC-Ly\|P5½" docs/otchety/gl3v/T4/C8/C8_CARD_h5.md
EXPECT: ≥ 5
EVIDENCE: 22 (rc 0)

G5 — h22: минимальная лестница с объявленной мощностью или отказ.
CHECK: grep -c "M22\|P22\|HK22" docs/otchety/gl3v/T4/C8/C8_CARD_h22.md
EXPECT: ≥ 10
EVIDENCE: 25 (rc 0)

G6 — диагностики dev воспроизводятся из скриптов `C8/diag/` (только чтение, stdout).
CHECK: python3 -W ignore docs/otchety/gl3v/T4/C8/diag/d3_h22.py | grep -c "оракул w 0,47 против B0\|M (0 параметров) к B0: М17 0.510897\|B0 → LIN: М17 B0 0.272543, LIN 0.273309; оракул w\* 0.47 +1.10 %"
EXPECT: 3
EVIDENCE: 3 (rc 0)

G7 — листы кодеру с владением `models_v2/gl3v/t4c8/*`, тестами `tests/test_gl3v_t4c8_*.py` и порядком «регистрация до счёта».
CHECK: grep -c "t4c8\|test_gl3v_t4c8\|до счёта" docs/otchety/gl3v/T4/C8/ARH8.md
EXPECT: ≥ 5
EVIDENCE: 14 (rc 0)

G8 — в C8 только свои файлы, вне владения ничего не записано (ручной гейт с командой-описью).
CHECK: ls docs/otchety/gl3v/T4/C8 docs/otchety/gl3v/T4/C8/diag
EXPECT: ARH8.md, C8_CARD_h1.md, C8_CARD_h5.md, C8_CARD_h22.md, GATES_ARH8.md, diag/{d0_key,d0_struct,d1_mix,d2_chan,d3_h22}.py
EVIDENCE: ARH8.md, C8_CARD_h1.md, C8_CARD_h22.md, C8_CARD_h5.md, diag, GATES_ARH8.md; diag: d0_key.py, d0_struct.py, d1_mix.py, d2_chan.py, d3_h22.py (rc 0)
