# GATES_K8A — листы K8-0 и K8-1 (kodir, автор T4, цикл 8, 29.11.2026)

Запуск CHECK — из корня рабочей копии `/Users/nilysenok/Desktop/Старое/PhD_Vol_trading_gl3v`. Реестр: закрыто 7 из 7; ABANDON 0; pending 0. Мутанты разд. 8 ARH8 пишет тестировщик.

G1 — K8-0: кадры h1, h5, h22 из архивных единиц и `t4c7` (PIN sha256 четырёх единиц), ключи и y сверены, dev ≤ 2021-12-31, живой FIX не читается.
CHECK: python3 -W ignore -m models_v2.gl3v.t4c8.inputs --check
EXPECT: rc 0; печать 4 PIN; h1 21454, h5 21386, h22 21097 строк, 17 бумаг; «OK»
EVIDENCE: rc 0; PIN T4C5H1 e8cac42e…, T4C7H1 09b3f904…, T4C7H5 c12eb1f6…, T4C5H22 f6ee7a34…; h1 21454, h5 21386, h22 21097; tp ≤ 2021-12-30; OK

G2 — отказ при подмене sha (до распаковки), отказ при расхождении ключа, y, F⁰, границы dev.
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c8_a_inputs.py
EXPECT: 14 passed
EVIDENCE: 14 passed

G3 — K8-1: якорь ln F = ln core + S_i(a_i + w·ℓ), w ∈ [0, 1]; w = 0 и ℓ = 0 ⇒ F = core побитно; θ = 0 и неактивные месяцы ⇒ F = core; пул ½ = геометрическое среднее; плацебо — сдвиг ровно на 252 сессии бумаги (не `np.roll`, не 251), первые 252 — A = 1; известный ответ; совпадение с `LinDesign` без блоков x; совместимость с `proc_r`.
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c8_a_anc2.py
EXPECT: 13 passed
EVIDENCE: 13 passed

G4 — K8-1: HHi — сжатие δ_i: w + δ_i восстановлены при λ → 0, δ ≡ 0 при λ → ∞, Σδ² убывает с λ; сетка (10; 1; 0,1) и θ = 0 ⇔ δ ≡ 0 (выход родителя S1 или пула побитно); w = ½ у пула.
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c8_a_hhi.py
EXPECT: 8 passed
EVIDENCE: 8 passed

G5 — PIT: изменение или удаление строк с датой после среза не меняет выпуски до среза (побитно), пул — только t⁺ < D; оператор S — по бумаге, свойство уровня на применённом множителе (≤ 1e-12).
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c8_a_anc2.py tests/test_gl3v_t4c8_a_hhi.py -k "pit or pool_uses or level or S_is"
EXPECT: passed, 0 failed
EVIDENCE: passed (по одному PIT-тесту в обоих файлах, тест пула и тест S)

G6 — все тесты автора листа зелёные.
CHECK: python3 -W ignore -m pytest -q tests/test_gl3v_t4c8_a_*.py
EXPECT: 35 passed
EVIDENCE: 35 passed

G7 — файлы ≤ 300 строк; `common`, `t4c7` не правились.
CHECK: wc -l models_v2/gl3v/t4c8/{inputs,anc2,anc2_i}.py
EXPECT: каждый ≤ 300
EVIDENCE: inputs 160, anc2 120, anc2_i 92 (`git status` по `common`, `t4c7` — без изменений)
