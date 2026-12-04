# GATES Л12 (разбор провала честного отбора, движок, круг 1) — закрыто 8 из 8, 04.12.2026 22:53 MSK

| № | Гейт | CHECK | EXPECT | EVIDENCE |
|---|---|---|---|---|
| G1 | Сверка: «как в коде» побитно = `a_sprav/baza` | `python3 scripts/trend/chest.py --run sverka` | позиции и params равны | `baza: позиции == a_sprav/baza побитно: True; params: True` (36 960 строк, расхождений 0) |
| G2 | «до 1 января Y, 0,40 %» побитно = `a_sprav/do_goda_Y`; строки = б `A_ITOG.md` | то же | равны | `R-040-zap == a_sprav/do_goda_Y: True; строки A_ITOG совпали (2.2e-16)` |
| G3 | «до 1 января Y, 0,05 %» побитно = `a_sprav/do_goda_Y_kom_005`; строки = г | то же | равны | `R-005-zap == …: True; строки A_ITOG совпали (3.6e-15)`; `chest/sverka.json: all_equal true` |
| G4 | Разбор 4 пунктов до круга | `python3 scripts/trend/chest.py --razbor && --report` | `CHEST_RAZBOR.md` из csv | файл есть; `--check` сверяет пересборку |
| G5 | Круг 1: 24 варианта в реестре, доки пересобираются | `python3 scripts/trend/chest.py --run krug1` | 24 строки + 2 «-zap» | `chest/reestr.csv`: 26 строк; `CHEST_KRUG1.md` |
| G6 | `--check` | `python3 scripts/trend/chest.py --check; echo rc=$?` | `OK`, rc 0 | `OK`, `rc=0` |
| G7 | Тесты | `python3 -m pytest tests/test_trend_chest.py -q` (и `TREND_SLOW=1`) | зелёный | `20 passed, 2 skipped`; `TREND_SLOW=1`: `22 passed` |
| G8 | Мутации пойманы (окно захватывает Y; мера из 11 чисел; делится на значение; общий набор по одной бумаге; знак в доле лет; бар стыка не исключён; строка после 27.02.2026) | перекомпиляция модуля с одной правкой и запуск целевого теста | тест падает на каждой | 7 из 7 упали (скрипт мутаций — в папке сессии, не в репозитории) |

Ограничения: `moex_volatility/**` не менялся (`git status`: только файлы владения Л12); не более 2 процессов счёта; данные позже 27.02.2026 не читались (обрезка при чтении, тест `test_rows_after_cutoff_never_reach_compute`).
