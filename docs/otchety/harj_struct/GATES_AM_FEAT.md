# GATES_AM_FEAT — лист AM-FEAT (копия F.G1–F.G4 из `GATES_AM.md`), кодер, 13.11.2026 18:41 по date

## F.G1 — вложение AMT = feat.parquet; AM(a ≡ 1) = AMT побитно; мутация AM-M3 ловится
CHECK: python3 -W ignore -m models_v2.s18.am_feat --check-nest
EXPECT: ≤ 1e-13 на 3124 сессиях; маски равны; AM(a:=1) побитно = AMT; мутант «L − τ − 1» ловится; выходы до и после равны; код 0
EVIDENCE: max отн. по c_w,c_m,p_w,p_m,u_m,sc,sp,su,Hc,Hp = 5.77e-15 (3124 сессии); build(AM, a := 1) побитно = build(AMT): True; мутант «граница L − τ − 1»: отн. 3.65e-01 → ЛОВИТСЯ, штатный 4.4e-16; «ОК», код 0

## F.G2 — окно: известный ответ, усечение сегментом, возраст без оборота самой сессии; мутации AM-M9, AM-M10
CHECK: python3 -W ignore -m models_v2.s18.am_feat --check-window
EXPECT: ручной расчёт 1e-15; 34 даты D_M 2022-04-29…2022-06-22, 0 у окна 5; медиана span22 = 24; мутанты ловятся; код 0
EVIDENCE: X^A(d=3) = 2.714285714286 (9,5/3,5), X^A(d=7) = 6.222222222222 (28/4,5); D_M: усечённое окно 22 — 34 дат (2022-04-29…2022-06-22), окно 5 — 0, медиана span22 = 24, span5 = 6; мутанты glue 1.0e+01, tau_self 6.2e-01, edge 4.5e-01 → ЛОВЯТСЯ; «ОК», код 0

## F.G3 — PIT: порча баров после d 18:40 и C_sessions после d не меняет признаки; мутация AM-M1
CHECK: python3 -W ignore -m models_v2.s18.am_feat --check-pit
EXPECT: 5 d (seed 0), виды AM и AMP — побитно те же; мутант a_{d+1} ловится; код 0
EVIDENCE: 10 из 10 «те же», 10 из 10 мутант «ЛОВИТСЯ» (мутант AMP — через несдвинутый a_{d+1}); «ОК», код 0

## F.G4 — тесты листа (пишет тестировщик)
CHECK: python3 -m pytest tests/test_s18_am_feat*.py -q
EXPECT: все прошли
EVIDENCE: 40 passed in 101.28s (при 18:41)

Выходы: `data/regen/harj_struct/AM/feat_{am,amt,amp}.parquet` (`--write`, 8 с). `feat.parquet` sha256 e31691e0d0dfff1f, `rck.parquet` 97d6fff21834f09e — не изменены.
Закрыто 4 из 4; ABANDON: 0.
