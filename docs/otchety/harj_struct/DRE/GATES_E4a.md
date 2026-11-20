# GATES_E4a — лист E4a (Ж-301/Ж-302, SPEC_E2_E4 разд. 7), автор kodir-2, 20.11.2026

Файлы: `models_v2/s19/dre2_frame.py` (К5), `models_v2/s19/dre2_mid.py` (К6). Срез — cut ≤ 2026-11-10, цены новых дат не читаются. Скрипты проверок — scratchpad `/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/e4a/` (`g*.py`); тесты пишет тестировщик (E5).
Запуск: `cd <корень> && PYTHONPATH=. python3 -W ignore <команда>`. EVIDENCE — фактический вывод запусков 20.11.2026 (по `date`, 20:2x–21:0x MSK).

| id | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|
| G1 ARX1 | `-m models_v2.s19.dre2_frame --check-arx`; `g1b_frame_issue.py` | rc 0: `frame_m(arch_nodes())` = `x1_w3_core.load()` побитно (колонки, dtype); то же при `arch_end_d` = 2026-06-30; строка выпуска из nodes: rv := stub, остальное = архиву; отказы | rc 0 «dre2_frame --check-arx: ok»; g1b: stub 1,0 и 7,0 — issue = 1999, кадр = архив[:n] побитно; отказ «две строки выпуска», отказ stub NaN; «G1b: ok» |
| G2 ARX2 | `-m models_v2.s19.dre2_mid --check-arx --only w5` | rc 0: `w5_at` = `W5/w5g.parquet` (exact); gap = `W5_GAP_PIT.csv` | rc 0, «ok» (и в полном прогоне G12) |
| G3 ARX3 | `… --only cm` | rc 0: `C_sessions` и `CM/feat` (exact) | rc 0, «ok»; время cm 27,7 с |
| G4 ARX4 | `… --only rck` | rc 0: 2198 строк `rck_at` = `R/rck.parquet` (`check_exact`, все колонки) | rc 0, «ok» |
| G5 ARX5 | `… --only wa_state` | rc 0: `wa_state_at` = `wa_state.parquet` (exact); `wa_data.build(prep)`: θ, s_end = метаданным; build ≡ state_from | rc 0, «ok» |
| G6 ARX6 | `… --only wa1` | rc 0: 2198 строк `wa1_at` = `W1-A1.parquet` (exact) | rc 0, «ok» (полный прогон) |
| G7 PIT1 | `g7_pit.py` | порча rv (и c, p) пар t⁺ > D не меняет β, F строк ≤ D (w5), параметры и C на D (rck, wa1) для 2022-03 и 2026-10; порча закрытых пар меняет (чувствительность); feat и wa_state на cut 2026-10-15 = префикс сохранённых | все строки True, «G7: ok», rc 0. Порча баров после d 18:40 — тест E2/E5 (`Src`), здесь не проверялась |
| G8 PIT2 | `g8_stub.py` | заглушка 1,0 / 7,0 — побитно одинаковые выходы w5, rck, wa1 (кроме столбца `rv` выхода — это сама заглушка); строка выпуска в начале месяца и в середине; параметры и C = архиву; мутант «строка выпуска в пуле» ломает равенство | все True, различается только `rv`; мутант пойман; «G8: ok», rc 0 |
| G9 PIT3 | `g9_theta.py` | y пула и дней месяца — от θ^Y, Y = год D; мутант «θ года пары» отличается | True / True / True, «G9: ok», rc 0 |
| G10 OTK1 | `g10_g11.py` | `r_loss.W5G` восстановлен после выхода, в т. ч. по исключению; мутант без `finally` обнаружен | True / True / True, «G10/G11: ok» |
| G11 OTK2 | `g10_g11.py` | временный файл W5-G вне проекта, после выхода каталога нет; снимок `data/regen`, `data/dre_fwd`, `DRE/` до и после равен | True / True / True / True |
| G12 CHK | `-m models_v2.s19.dre2_mid --check-arx` (все звенья) | rc 0, «ok»; снимок sha входов и `data/dre_fwd` до/после равен | rc 0, «dre2_mid --check-arx: ok», всего 1:35 |
| G13 TIME | вывод G12 и `g13_time.py` | замер секунд: месяц S-RCK и месяц W1-A1 записан (❓ 4) | полный проход 107 месяцев: S-RCK 6,5 с, W1-A1 9,0 с; месяц S-RCK 0,09–0,11 с, месяц W1-A1 0,12–0,13 с; накладные (кадр, слои) 0,25 с; C/CM 27,7 с; склад W1-A без `fit` 2,3 с (`fit` всех θ — 50,6 с, в выпуске не нужен) |
| G14 NAM | `g14_ast.py` | нет `LAST_SESSION`; запись только временного файла W5-G; замороженные файлы не менялись; ≤ 500 строк | frame 102, mid 218 строк; записи []/['to_parquet']; изменённых замороженных нет; «G14: ok» |

Реестр: закрыто 14 из 14 (оговорка: порча баров после d 18:40 в G7 не гонялась — это проверка `Src` листа E2 и тестов E5).
