# Финальные модели и стратегии

Состояние рабочей копии `gl3-r6-h5-dev` на 19 декабря 2026 года.
Финалом здесь считается принятый исследовательский результат для конкретной задачи.
Статус допуска к реальной торговле этим не устанавливается.

## Что использовать

| Задача | Итог и ограничения | Код и подтверждение |
|---|---|---|
| Прогноз волатильности | [Сводка FIX R7](docs/otchety/gl3v/SVOD/SVOD.md) включает GJR-GARCH, HAR-J, XGBoost, LightGBM, LSTM, GRU и гибрид. Для каждого горизонта роли заданы отдельно. | `models_v2/gl3v/` и манифесты [h1](docs/otchety/gl3v/FIX/FIX_h1.json), [h5](docs/otchety/gl3v/FIX/FIX_h5.json), [h22](docs/otchety/gl3v/FIX/FIX_h22.json). В [R7](docs/otchety/gl3v/FIX/IZMENENO_R7.md) сменился канал гибрида h5. |
| Выпуск прогнозов SBER | Состав и контрольные суммы записаны в [FREEZE v2](docs/otchety/harj_fwd/FREEZE_v2.json) и [DRe r3](docs/otchety/harj_struct/DRE/FREEZE_r3.json). | `models_v2/s17/`, `models_v2/s19/`, `scripts/fwd/` и модули, входящие в эти фиксации. |
| Самостоятельные S1–S6 | [V6](docs/otchety/s1_s6_full_redevelopment_v6/CHECKPOINT.json) фиксирует шесть завершённых стратегий по 17 бумаг. Для [S6](docs/otchety/S6_V6_FINAL_REPORT.md) квалификацию прошли 0 из 17. | `scripts/analysis/s16v6_*`, `s6fin_*`, [конфигурации](docs/otchety/s1_s6_full_redevelopment_v6/TICKER_FINAL_CONFIGURATIONS.csv) и `S1…S6/STRATEGY_COMPLETE.json`. |
| Общий портфель S1–S6 | [Итог V3](docs/otchety/s1_s6_development_v3/FINAL_REPORT.md) получен на истории, использованной для отбора. В V6 общий портфель не запускался. | `scripts/analysis/s16dev_*`, [результат общего расчёта](docs/otchety/s1_s6_development_v3/joint_v2/COMPLETE.json) и [источники контролей](docs/otchety/s1_s6_full_inventory/SOURCE_VERSION_CHAIN.md). |
| Исторические параметры S1 | [Отдельный расчёт completion_v3](docs/otchety/s1_all_tickers/completion_v3/FINAL_REPORT.md) использует реконструкции с оговорками. | `scripts/analysis/s1_completion_*`, контракт `d68402b3a2a4` и [аудит](docs/otchety/s1_all_tickers/completion_v3/FINAL_AUDIT.json). |
| Отдельное исследование S6 на SBER | [V9](docs/otchety/S6_SBER_V9_FINAL.md) служит контролем. Статус экспериментальный. | `scripts/analysis/s6v9_*` и [проверка лимитов участия](docs/otchety/S6_SBER_V9_PARTICIPATION.md). |

## Что осталось от предыдущих версий

| Этап | Задача и вывод |
|---|---|
| [Раунд 3](docs/otchety/2026-11-03_gl3_r3.md) и [раунд 4](docs/otchety/2026-11-04_gl3_r4.md) | Проверяли альтернативные признаки и режимы. В раунде 3 нового кандидата не выбрали. В раунде 4 ни один горизонт не прошёл критерии допуска. |
| [Гибрид SBER](docs/otchety/HARJ_HYBRID_SBER_V7_M10_MOE_FINAL.md), [пилот X1](docs/otchety/HARJ_HYBRID_SBER_X1_PILOT_PLAN.md) и [структурные эксперименты](docs/otchety/harj_struct/W15/W15_REPORT.md) | Проверяли дополнительные сигналы, сочетания прогнозов и поправки к базовой модели. Результаты экспериментов отделены от состава зафиксированных выпусков. |
| [Переработка портфеля S1](docs/otchety/S1_PORTFOLIO_REDESIGN.md), [полный капитал](docs/otchety/S1_FULL_CAPITAL_FINAL.md), [S1–S5](docs/otchety/S1_S5_FINAL_RESEARCH_REPORT.md) и [первый общий расчёт](docs/otchety/S1_S6_FINAL_REPORT.md) | Проверяли размер позиции, кассу, издержки и отбор по тикерам. Для следующих версий сохранились выбранные контрольные книги, исходные манифесты и входные данные. |
| [V4 для S1–S6](docs/otchety/S1_S6_TARGETED_IMPROVEMENT_V4_FINAL.md) и [V5 для S1](docs/otchety/S1_DEEP_IMPROVEMENT_V5_FINAL.md) | Новых изменений не приняли. Базовые проверки V6 сверяют полные поставки этих этапов. |
| [S6 V7](docs/otchety/S6_V7_FINAL_RESEARCH_REPORT.md), [V8](docs/otchety/S6_SWING_V8_FINAL.md) и [расширение V9](docs/otchety/S6_SBER_V9_MULTIANGLE_FINAL.md) | Проверяли входы VWAP, перенос позиции и дополнительные фильтры. В расширении V9 из 70 вариантов ни один не стал новой конфигурацией. |
| [Пилот Strategy V4](docs/otchety/STRATEGY_V4_SBER_S6_FINAL.md) и [план V5](docs/otchety/S6_SBER_STRATEGY_V5_PLAN.md) | Четыре конфигурации пилота отклонены. По итогам диагностики V5 ни один механизм не допущен к пилоту. В каталогах этих двух этапов оставлены описания. |
| Ранние сканеры главы 4 | `chapter4_master.py` подбирал параметры на тестовых годах. Его оценки служили верхней границей. Последовательность стадий 3–10 из [README](README.md) сохраняется вместе с общими функциями расчёта. |

Команды в исторических отчётах описывают среду на дату эксперимента. Для снятых с использования запусков полное воспроизведение из текущей папки больше не предусмотрено. В частности, убраны промежуточные книги, копии исходников и старые тесты удалённых вариантов.

Некоторые ранние модули по-прежнему нужны. Например, `s16v6_publish_v15` вызывает `v12`, а тот использует `v11`. Публикация общего портфеля V3 проверяет контрольные суммы всего аудита V2. Файлы, необходимые для таких проверок, остаются в исходных каталогах.
