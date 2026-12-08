# RASSHIR — расширенная панель гибрида (Z04), 08.12.2026

Статус: разработка; данные и цели позже 27.02.2026 не читались, отложенная выборка не открывалась. Построено: `python3 -m models_v2.gl3v.gibrid.rasshir --check`. Числа ниже — из файлов этого прогона.

## 1. Проверка сдвига (Д1)

Корреляция столбца (ln f для прогнозов) с ln RV дня d+s бумаги, s = −2…+1; последний известный день — s = 0. Вердикт: «ок» — максимум при s = 0; «плоский профиль» — максимум выше корреляции при s = 0 меньше чем на 0,02 (проверка — подменой данных); «п/п» — календари и события: проверка подменой. «утечка?» — максимум при s = +1.

Подмена данных после d (D = 30.06.2020; различий в строках date ≤ D): sostoyanie: 0, div_s: 0, div_m: 0, cbr: 0.

Полные корреляции — `SDVIG_R.csv`. Панели full (2017–2025):

| stolbec | h1 | h5 | h22 | corr(s=0) |
|---|---|---|---|---|
| f_st | +0 ок | +0 ок | +0 ок | 0.919 |
| f_harj_ras | +0 ок | +0 ок | +0 ок | 0.856 |
| f_harj_toch | +0 ок | +0 ок | -2 замечание: максимум назад | 0.931 |
| f_harj_k11 | +0 ок | +0 ок | +0 ок | 0.842 |
| f_lgbm_bs |  |  | -2 плоский профиль | — |
| f_gru | +0 ок | -1 плоский профиль | -2 плоский профиль | 0.704 |
| f_lstm | +0 ок | -2 плоский профиль | -2 плоский профиль | 0.659 |
| f_harc |  | +0 ок | +0 ок | — |
| f_h1_harj |  | +0 ок | +0 ок | — |
| f_h1_lgbm |  | +0 ок | +0 ок | — |
| f_h1_xgb |  | +0 ок | +0 ок | — |
| f_h1_xgb_opora |  | +0 ок | +0 ок | — |
| f_h5_harj |  |  | +0 ок | — |
| f_h5_lgbm |  |  | +0 ок | — |
| f_h5_xgb |  |  | +0 ок | — |
| f_h5_xgb_opora |  |  | +0 ок | — |
| f_xgb_opora_exp | +0 ок | +0 ок | +0 ок | 0.928 |
| f_st_exp | +0 ок | +0 ок | +0 ок | 0.921 |
| s_ur22 | +0 ок | +0 ок | +0 ок | 0.737 |
| s_ur66 | +0 ок | +0 ок | +0 ок | 0.810 |
| s_ur252 | +0 ок | +0 ок | +0 ок | 0.899 |
| s_rang252 | +0 ок | +0 ок | +0 ок | 0.833 |
| s_skachok | +0 ок | +0 ок | +0 ок | 0.109 |
| s_skachok_flag | +0 ок | +0 ок | +0 ок | 0.122 |
| s_rynok | +0 ок | +0 ок | +0 ок | 0.738 |
| s_rynok_otkl | +0 ок | +0 ок | +0 ок | 0.690 |
| s_razbros | -2 замечание: максимум назад | +1 плоский профиль | +0 ок | 0.060 |
| dow_d | +0 п/п | +0 п/п | +0 п/п | -0.114 |
| dow_tp | +1 п/п | +0 п/п | -2 п/п | 0.010 |
| vyh_d | +0 п/п | +0 п/п | +0 п/п | -0.270 |
| vyh_tp | +1 п/п | -2 п/п | -2 п/п | -0.101 |
| kal_d | +1 п/п | +1 п/п | +1 п/п | -0.038 |
| kal_tp | +1 п/п | +1 п/п | +1 п/п | -0.037 |
| div_s_okno | +1 п/п | +0 п/п | +0 п/п | -0.014 |
| div_s_gap_tp | +1 п/п | +0 п/п | — п/п | -0.014 |
| div_s_g | +1 п/п | +1 п/п | -2 п/п | 0.006 |
| div_s_g2 | +1 п/п | +1 п/п | +1 п/п | 0.003 |
| div_m_okno | +1 п/п | -1 п/п | +0 п/п | -0.014 |
| div_m_gap_tp | +1 п/п | -1 п/п | +1 п/п | -0.014 |
| div_m_g | +1 п/п | +1 п/п | -1 п/п | 0.006 |
| div_m_g2 | +1 п/п | +1 п/п | -2 п/п | 0.003 |
| cbr_okno | +1 п/п | +1 п/п | +1 п/п | 0.026 |
| cbr_dni_do | +1 п/п | +1 п/п | +1 п/п | -0.006 |

Панели PRED2017 (2015–2016):

| stolbec | h1 | h5 | h22 | corr(s=0) |
|---|---|---|---|---|
| f_harj | +0 ок | +0 ок | -2 замечание: максимум назад | 0.812 |
| f_xgb_opora_exp | +0 ок | +0 ок | +0 ок | 0.902 |
| f_st_exp | +0 ок | +0 ок | +1 плоский профиль | 0.879 |
| f_harc_syroj |  | +0 ок |  | — |
| f_xgb_tree_val_nechisto | +0 ок | +0 ок | +0 ок | 0.860 |
| f_lgbm_blok_nechisto | +0 ок |  |  | 0.896 |
| s_ur22 | +0 ок | +0 ок | +0 ок | 0.690 |
| s_ur66 | +0 ок | +0 ок | +0 ок | 0.764 |
| s_ur252 | +0 ок | +0 ок | +0 ок | 0.887 |
| s_rang252 | +0 ок | +0 ок | +0 ок | 0.866 |
| s_skachok | +0 ок | +0 ок | +0 ок | 0.144 |
| s_skachok_flag | +0 ок | +0 ок | +0 ок | 0.125 |
| s_rynok | +0 ок | +0 ок | +0 ок | 0.560 |
| s_rynok_otkl | +0 ок | +0 ок | +0 ок | 0.429 |
| dow_d | +1 п/п | +1 п/п | +1 п/п | -0.019 |
| dow_tp | -1 п/п | +1 п/п | -2 п/п | -0.008 |
| vyh_d | — п/п | — п/п | — п/п | — |
| vyh_tp | — п/п | — п/п | — п/п | — |
| kal_d | — п/п | — п/п | — п/п | — |
| kal_tp | — п/п | — п/п | — п/п | — |
| div_s_okno | +1 п/п | +0 п/п | +0 п/п | -0.019 |
| div_s_gap_tp | +1 п/п | -2 п/п | — п/п | -0.019 |
| div_s_g | +1 п/п | +0 п/п | +0 п/п | 0.027 |
| div_s_g2 | +1 п/п | +0 п/п | +0 п/п | -0.019 |
| div_m_okno | +1 п/п | +0 п/п | +0 п/п | -0.019 |
| div_m_gap_tp | +1 п/п | -2 п/п | +1 п/п | -0.019 |
| div_m_g | +1 п/п | +0 п/п | +0 п/п | 0.027 |
| div_m_g2 | +1 п/п | +0 п/п | +0 п/п | -0.019 |
| cbr_okno | -2 п/п | +0 п/п | +1 п/п | 0.003 |
| cbr_dni_do | -2 п/п | -2 п/п | -2 п/п | -0.044 |

## 2. Сверка М17 дополнительных рядов с источниками

| ryad | h | period | istochnik | po_paneli | znakov | sovpalo |
|---|---|---|---|---|---|---|
| f_xgb_opora | 1 | full | 0.376777 | 0.376777 | 6 | да |
| f_xgb_opora | 1 | T2019 | 0.279621 | 0.279621 | 6 | да |
| f_st | 1 | full | 0.370600 | 0.370607 | 4 | да |
| f_st | 1 | T2019 | 0.284600 | 0.284574 | 4 | да |
| f_harj_ras | 1 | full | 0.440900 | 0.440936 | 4 | да |
| f_harj_ras | 1 | T2019 | 0.298536 | 0.298536 | 6 | да |
| f_harj_toch | 1 | full | 0.373700 | 0.373703 | 4 | да |
| f_harj_k11 | 1 | full | 0.488425 | 0.488425 | 6 | да |
| f_gru | 1 | full | 0.425100 | 0.425138 | 4 | да |
| f_lstm | 1 | full | 0.437500 | 0.437468 | 4 | да |
| f_xgb_opora | 5 | full | 0.656525 | 0.656525 | 6 | да |
| f_xgb_opora | 5 | T2019 | 0.386649 | 0.386649 | 6 | да |
| f_st | 5 | full | 0.638000 | 0.637980 | 4 | да |
| f_st | 5 | T2019 | 0.394400 | 0.394364 | 4 | да |
| f_harj_ras | 5 | full | 0.691800 | 0.691797 | 4 | да |
| f_harj_ras | 5 | T2019 | 0.407206 | 0.407206 | 6 | да |
| f_harj_toch | 5 | full | 0.633400 | 0.633380 | 4 | да |
| f_harj_k11 | 5 | full | 0.725221 | 0.725221 | 6 | да |
| f_gru | 5 | full | 0.699200 | 0.699177 | 4 | да |
| f_lstm | 5 | full | 0.718000 | 0.717999 | 4 | да |
| f_harc | 5 | full | 0.610600 | 0.610584 | 4 | да |
| f_lgbm_zerna | 5 | full | 0.625507 | 0.625507 | 6 | да |
| f_xgb_opora | 22 | full | 0.776789 | 0.776789 | 6 | да |
| f_xgb_opora | 22 | T2019 | 0.444231 | 0.444231 | 6 | да |
| f_st | 22 | full | 0.751300 | 0.751275 | 4 | да |
| f_st | 22 | T2019 | 0.448700 | 0.448687 | 4 | да |
| f_harj_ras | 22 | full | 0.836300 | 0.836281 | 4 | да |
| f_harj_ras | 22 | T2019 | 0.462513 | 0.462513 | 6 | да |
| f_harj_toch | 22 | full | 0.895300 | 0.895330 | 4 | да |
| f_harj_k11 | 22 | full | 0.882000 | 0.882000 | 6 | да |
| f_lgbm_bs | 22 | full | 0.848841 | 0.848841 | 6 | да |
| f_lgbm_bs | 22 | T2019 | 0.415257 | 0.415257 | 6 | да |
| f_gru | 22 | full | 0.773700 | 0.773746 | 4 | да |
| f_lstm | 22 | full | 0.814800 | 0.814809 | 4 | да |
| f_harc | 22 | full | 0.723100 | 0.723096 | 4 | да |

М17 рядов без числа в источнике (справочно; `М17_BEZ_CHISLA_R.csv`):

| ryad | h | period | m17 |
|---|---|---|---|
| f_xgb_opora_exp | 1 | full | 0.429853 |
| f_st_exp | 1 | full | 0.417235 |
| f_xgb_opora_exp | 1 | T2019 | 0.278612 |
| f_st_exp | 1 | T2019 | 0.281628 |
| f_harj_toch | 1 | T2019 | 0.292050 |
| f_harj_k11 | 1 | T2019 | 0.300500 |
| f_gru | 1 | T2019 | 0.317651 |
| f_lstm | 1 | T2019 | 0.323987 |
| f_xgb_opora_exp | 1 | Y2026 | 0.566851 |
| f_harj_ras | 1 | Y2026 | 0.529467 |
| f_harj_toch | 1 | Y2026 | 0.520893 |
| f_harj_k11 | 1 | Y2026 | 0.595456 |
| f_gru | 1 | Y2026 | 0.575799 |
| f_lstm | 1 | Y2026 | 0.661785 |
| f_xgb_opora_exp | 5 | full | 0.796763 |
| f_st_exp | 5 | full | 0.763275 |
| f_xgb_opora_exp | 5 | T2019 | 0.384124 |
| f_st_exp | 5 | T2019 | 0.387137 |
| f_harj_toch | 5 | T2019 | 0.411335 |
| f_harj_k11 | 5 | T2019 | 0.406838 |
| f_gru | 5 | T2019 | 0.376542 |
| f_lstm | 5 | T2019 | 0.372130 |
| f_harc | 5 | T2019 | 0.404978 |
| f_xgb_opora_exp | 5 | Y2026 | 0.492634 |
| f_harj_ras | 5 | Y2026 | 0.572803 |
| f_harj_k11 | 5 | Y2026 | 0.587184 |
| f_gru | 5 | Y2026 | 0.638926 |
| f_lstm | 5 | Y2026 | 0.733671 |
| f_harc | 5 | Y2026 | 0.525082 |
| f_xgb_opora_exp | 22 | full | 0.975573 |
| f_st_exp | 22 | full | 0.925817 |
| f_xgb_opora_exp | 22 | T2019 | 0.425316 |
| f_st_exp | 22 | T2019 | 0.425509 |
| f_harj_k11 | 22 | T2019 | 0.464379 |
| f_gru | 22 | T2019 | 0.474779 |
| f_lstm | 22 | T2019 | 0.444138 |
| f_xgb_opora_exp | 22 | Y2026 | 0.649493 |
| f_harj_ras | 22 | Y2026 | 0.717411 |
| f_harj_k11 | 22 | Y2026 | 0.711525 |
| f_lgbm_bs | 22 | Y2026 | 0.555776 |
| f_gru | 22 | Y2026 | 0.971652 |
| f_lstm | 22 | Y2026 | 1.048484 |

Сводка — ряд, М17 full, покрытие:

| ryad | full h1/h5/h22 | сошлось |
|---|---|---|
| f_xgb_opora | 0.3768/0.6565/0.7768 | да (3 из 3) |
| f_st | 0.3706/0.6380/0.7513 | да (3 из 3) |
| f_harj_ras | 0.4409/0.6918/0.8363 | да (3 из 3) |
| f_harj_toch | 0.3737/0.6334/0.8953 | да (3 из 3) |
| f_harj_k11 | 0.4884/0.7252/0.8820 | да (3 из 3) |
| f_gru | 0.4251/0.6992/0.7737 | да (3 из 3) |
| f_lstm | 0.4375/0.7180/0.8148 | да (3 из 3) |
| f_harc | —/0.6106/0.7231 | да (2 из 2) |
| f_lgbm_zerna | —/0.6255/— | да (1 из 1) |
| f_lgbm_bs | —/—/0.8488 | да (1 из 1) |
| f_xgb_opora_exp | 0.4299/0.7968/0.9756 | числа источника нет |
| f_st_exp | 0.4172/0.7633/0.9258 | числа источника нет |

Покрытие ключей панели (h1/h5/h22):

| stolbec | full | T2019 | Y2026 | PRED2017 |
|---|---|---|---|---|
| f_xgb_opora_exp | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/0.94 |
| f_st | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 0.00/0.00/0.00 | —/—/— |
| f_st_exp | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 0.00/0.00/0.00 | 1.00/1.00/1.00 |
| f_harj_ras | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | —/—/— |
| f_harj_toch | 1.00/1.00/1.00 | 1.00/1.00/0.00 | 1.00/0.00/0.00 | —/—/— |
| f_harj_k11 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | —/—/— |
| f_lgbm_bs | 0.00/0.00/1.00 | 0.00/0.00/1.00 | 0.00/0.00/1.00 | —/—/— |
| f_gru | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | —/—/— |
| f_lstm | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | —/—/— |
| f_harc | 0.00/1.00/1.00 | 0.00/1.00/0.00 | 0.00/1.00/0.00 | —/—/— |
| s_ur22 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| s_ur66 | 0.99/0.99/0.99 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| s_ur252 | 0.98/0.98/0.98 | 1.00/1.00/1.00 | 0.91/0.91/0.88 | 0.78/0.78/0.78 |
| s_rang252 | 0.98/0.98/0.98 | 1.00/1.00/1.00 | 0.91/0.91/0.88 | 0.78/0.78/0.78 |
| s_skachok | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| s_skachok_flag | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| s_rynok | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| s_rynok_otkl | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 0.79/0.79/0.79 |
| s_razbros | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| dow_d | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| dow_tp | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| vyh_d | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| vyh_tp | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| kal_d | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| kal_tp | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| div_s_okno | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| div_s_gap_tp | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| div_s_g | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| div_s_g2 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| div_m_okno | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| div_m_gap_tp | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| div_m_g | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| div_m_g2 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| cbr_okno | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 |
| cbr_dni_do | 0.96/0.96/0.96 | 0.95/0.95/0.95 | 1.00/1.00/1.00 | 0.95/0.95/0.95 |
| f_xgb_tree_val_nechisto | —/—/— | —/—/— | —/—/— | 0.50/0.49/0.46 |
| f_lgbm_blok_nechisto | —/—/— | —/—/— | —/—/— | 0.50/0.00/0.00 |
| f_harc_syroj | —/—/— | —/—/— | —/—/— | 0.00/0.50/0.00 |
| f_harj | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 0.63/0.63/0.62 |
| f_h1_harj | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | —/— |
| f_h1_lgbm | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 | —/— |
| f_h1_xgb | 1.00/1.00 | 1.00/1.00 | 0.00/0.00 | —/— |
| f_h1_xgb_opora | 1.00/1.00 | 1.00/1.00 | 0.00/0.00 | —/— |
| f_h5_harj | 1.00 | 1.00 | 1.00 | — |
| f_h5_lgbm | 1.00 | 1.00 | 1.00 | — |
| f_h5_xgb | 1.00 | 1.00 | 0.00 | — |
| f_h5_xgb_opora | 1.00 | 1.00 | 0.00 | — |

## 3. Словарь столбцов

| столбец | смысл | источник | оговорка |
|---|---|---|---|
| `f_xgb_opora_exp` | опора XGBoost без деревьев (лог-HAR lxc62g), форма exp(ŷ) — без поправки s² | PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/opora_k14/opora_lxc62g_h*.parquet; Y2026 — period2/opora_lxc62g_h*.parquet | числа источника нет (в панели есть форма версии `f_xgb_opora`, совпала с запиской); якорь 2015, 2016 — честно по дате; Y2026: ŷ якоря 2026 есть, формы — нет |
| `f_st` | прежняя опора `st` без деревьев, форма T2v: exp(ŷ + s²_в/2) | PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/opora_k14/opora_st_h*.parquet + PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/ostatki/T28st_0/* | собрана формулой T2v из готовых файлов (s²_в — дисперсия остатков валидации якорей 2017…Y, ddof=1; обучения нет); якорь 2026 — остатков нет, ряда нет |
| `f_st_exp` | та же опора `st`, форма exp(ŷ) | PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/opora_k14/opora_st_h*.parquet | годится и для 2015–2016; h22, якорь 2015 (113 пар): есть прогнозы ≈ 4e-10, М17 2015 года огромен |
| `f_harj_ras` | HAR-J K14 с расширяющимся окном | PhD_Vol_trading_gl3v_harj/data/regen/gl3v/HARJ/OKNO2/O2.RAS.* | 2017–2020 побитно равна K14; T2019 равна K14; справочный счёт, не отбор |
| `f_harj_toch` | прежняя «точная» HAR-J выпуска R14 (КЛ1) | PhD_Vol_trading_gl3v/data/regen/gl3v/KAL/KAL.HARJ.KL1.full.h1; T1/T1c10.E1.KL1.full.h5; UPR8/UPR8.HJ22.N1_full | h1 с КЛ1 (f_s0), h5 КЛ1, h22 UPR8.HJ22.N1; T2019: файлы `T2019.HARJ.exact_h{1,5}` (числа нет), h22 — нет; 2026 только h1 |
| `f_harj_k11` | прежняя базовая HAR-J K11.Jl15 | PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady/HARJ_K11.Jl15_* | строка сравнения, не отбор |
| `f_lgbm_bs` | LightGBM h22 без дивидендного сигнала | PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_*_h22.parquet | только h22; в базовой панели h22 — версия с сигналом (`announce_pit ≤ d`) |
| `f_gru` | GRU с калибровкой КЛ1 (f_s0) | PhD_Vol_trading_gl3v/data/regen/gl3v/KAL/KAL.GRU.KL1.full.h*; T2019/T2019.GRU_h* | T2019: файл `T2019.GRU_h*` (числа М17 нет); весь выигрыш h22 даёт калибровка уровня |
| `f_lstm` | LSTM с калибровкой КЛ1 (f_s0) | PhD_Vol_trading_gl3v/data/regen/gl3v/KAL/KAL.LSTM.KL1.full.h*; T2019/T2019.LSTM_h* | как GRU |
| `f_harc` | HAR-C с КЛ1: h5 — готовый ряд, h22 — сырой ряд × множитель `kal.pit.factor(KL1)` по закрытым парам | PhD_Vol_trading_gl3v/data/regen/gl3v/KAL/KAL.HARC.KL1.full.h5; T1/T1c9.HARC22.full.h22; T2019/T2019.HARC.both_h5 | h22: готового ряда с КЛ1 нет, множитель — код выпуска R14, обучения компоненты нет; h1 нет; h22 только full |
| `f_h1_harj` | прогноз HAR-J h1 на ту же дату d (известен на d) | панель h1 (Z01) | в панелях h5 и h22; столбцы f_h1_{harj,lgbm,xgb,xgb_opora} |
| `f_h5_harj` | прогноз HAR-J h5 на ту же дату d | панель h5 (Z01) | в панели h22; столбцы f_h5_{harj,lgbm,xgb,xgb_opora} |
| `s_ur22` | ln RV_d − среднее ln RV за 22 дня (включая d) | PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet | окно 22/66/252 торговых дня бумаги; неполное окно или rv ≤ 0 → NaN (без подстановок) |
| `s_rang252` | доля из последних 252 значений ln RV, не больших ln RV_d | PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet | NaN, пока нет 252 значений |
| `s_skachok` | доля скачковой компоненты дня jump_d / rv_d (0…1); `s_skachok_flag` — доля ≥ 0,5 | PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet | порог 0,5 задан до счёта |
| `s_rynok` | среднее ln RV дня d по бумагам даты (не менее 12 бумаг); `s_rynok_otkl` — отклонение от среднего за 252 даты | PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet | ряд дат: выходные сессии 2025–2026 входят |
| `s_razbros` | ст. откл. (ddof=1) ln f трёх компонент (HAR-J, LightGBM, XGBoost) на строке | панель Z01 | в PRED2017 — NaN (компонент нет) |
| `dow_d` | день недели даты прогноза (0 = пн … 6 = вс); `dow_tp` — даты цели | даты панели |  |
| `vyh_d` | сессия выходного дня (DSVD) в дату прогноза; `vyh_tp` — в дату цели | docs/issledovaniya/2026-10-30_kalendar_moex_2025_2026.csv | `kal_*` = 1, если дата есть в календаре MOEX (2025–2026); до 2025 календаря нет, флаг 0 выведен из года (DSVD-сессий не было); дата публикации календаря в репозитории не найдена — допущение «известен заранее» |
| `div_s_okno` | строгое правило: событие (дата гэпа) в (d, tp], известность = max(announce_pit, реестр − 10 дней) ≤ d; `div_s_gap_tp` — гэп ровно в tp; `div_s_g` = ln(1 − ΣDPS/P_d); `div_s_g2` = g² | docs/issledovaniya/div_sverka_svod.csv через `t4k1s.events.load` (строгий набор Д8) | g = NaN, если ΣDPS/P_d ∉ (0,1) (g² = 0, как в K1); в h22 `div_s_gap_tp` ≡ 0 |
| `div_m_okno` | мягкое правило: известность = `announce_pit ≤ d`; столбцы `div_m_*` как `div_s_*` | то же | справочно: `announce_pit` — дата рекомендации совета директоров, не решения собрания |
| `cbr_okno` | в (d, tp] есть заседание, известное на d (`known_from ≤ d`); `cbr_dni_do` — календарных дней до ближайшего известного заседания после d | data/calendar/cbr.csv | плановые известны с 1 января года (`known_from`); внеплановые — со своей даты, вперёд d не попадают; NaN в конце декабря (календарь следующего года ещё не известен) |
| `f_harc_syroj` | PRED2017: HAR-C h5, шаг 2016, ряд без КЛ1 | PhD_Vol_trading_gl3v/data/regen/gl3v/T1/T1-C3B-HARC-F_h5.parquet | правило обучения шага 2016 в источнике не проверено |
| `f_xgb_tree_val_nechisto` | PRED2017, НЕ ЧИСТО: валидационные прогнозы деревьев версии XGBoost по 2016 году, exp(ŷ) | PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/ostatki/T28lxc62gv100 (h1), T28lxc62gv25 (h5, h22)/*_2017 | итоговая модель якоря 2017 обучена и на этом году; в сравнениях как честная — не использовать |
| `f_lgbm_blok_nechisto` | PRED2017, НЕ ЧИСТО: блок остановки LightGBM h1 по 2016 году, среднее трёх зёрен | PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/h1/N.dev.parquet (part = tr_es) | по этим строкам выбрано число деревьев; только h1 |

sha256 прочитанных файлов (по файлам — `SHA_ISTOCHNIKOV_R.csv`):

| файл или каталог | sha256 (каталог — сумма сумм) | файлов |
|---|---|---|
| PhD_Vol_trading_gl3v/data/regen/gl3v/KAL/KAL.GRU.KL1.full.h1.parquet | 805c55b2a6fcb55a8a72fac4aed30f56c4596767a7f548717492185150e43545 | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/KAL/KAL.GRU.KL1.full.h22.parquet | e4cf7d1f21df2971075bdadf20f547cb061dda7b40a86a3ba47d492e143fe852 | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/KAL/KAL.GRU.KL1.full.h5.parquet | 4be19a26f08be38e8f2b9e3c90936dc236725b62671f502fa29246e5747ae5a0 | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/KAL/KAL.HARC.KL1.full.h5.parquet | 095667fc930eb5646819fbb8dc1dcd8c41d1ac7ae8d90b6ade5a76e66fefdb3f | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/KAL/KAL.HARJ.KL1.full.h1.parquet | 97911614021f12c67566f41a0ef6cd02fdf95924107e86a785338159a91c8e06 | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/KAL/KAL.LSTM.KL1.full.h1.parquet | cbefe15790895654433e725e93c68955c64eecb4fe42ca3269fd2e3c6185ee60 | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/KAL/KAL.LSTM.KL1.full.h22.parquet | ec5fe42deddaca9ba8b749cf7edf29dedfaa14add4cb388d19063ec4dbdc41aa | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/KAL/KAL.LSTM.KL1.full.h5.parquet | 3509c78eae56e3e0fead9730d9edc55c58425e12e4627e978f48e4d8a3e7d330 | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/T1/T1-C3B-HARC-F_h5.parquet | 77d5ac9f96c24721ac104e48eb258032280c2ce9c28d9a654ca64d45001a7748 | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/T1/T1c10.E1.KL1.full.h5.parquet | afaa2f2bd60f0dccc69c29229fc1359abc60aab187696570013f10bd84fc06c0 | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/T1/T1c9.HARC22.full.h22.parquet | 698208ddd3bccefdb47da7226a79d490a7b299bea3e21d94780956b543aa0fe0 | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/T2019/T2019.GRU_h1.parquet | ce8e21247bcd6e3932233848fd3f105ed52bc57c56782a7fc68a5c1c3559f6c5 | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/T2019/T2019.GRU_h22.parquet | 2a81495b10ee796bb56f398e89e946b657502f15626dd90ea256d9b5e62f5000 | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/T2019/T2019.GRU_h5.parquet | 6734c68534579e8cb86d8ed210ef9e62db273d27deaa16a708ba1ae01cd65348 | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/T2019/T2019.HARC.both_h5.parquet | 2e5d4ca8c351f4e617333a8678fc7bd59cc2e52e52b61a4ad9b37fed2c20d756 | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/T2019/T2019.HARJ.exact_h1.parquet | 2dbbf4af575ae87470a2520491cd57400a8ed78b5894a41bcbdeaeb4f78f74dd | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/T2019/T2019.HARJ.exact_h5.parquet | 74f0c207bbb3c1d5491a1006d34e5f83360c546bef6c7bc6a2ec747e0813a8bb | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/T2019/T2019.LSTM_h1.parquet | 48decea28b66ca5fdf5a74adafc7bcec0f725d663e3a3a45b03a18088a692b1f | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/T2019/T2019.LSTM_h22.parquet | a9e0af8f8319be4f8e4c45850b3952589369e7510dad44ed0c1e9079cf65d148 | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/T2019/T2019.LSTM_h5.parquet | 6300401cc3056f69a17552e57ca3594eb254554a5014969e13e107a7bf1893d2 | 1 |
| PhD_Vol_trading_gl3v/data/regen/gl3v/UPR8/UPR8.HJ22.N1_full.parquet | ebf2563f7dce21ce7109f0d3d9d7aa9090565ba5121c5ccc05cd92119846cf37 | 1 |
| PhD_Vol_trading_gl3v_harj/data/regen/gl3v/HARJ/OKNO2/O2.RAS.T2019_h1.parquet | cd8bce9b8cea1faafde0e42c15464b0719d21615149e98c44081e45c2a3f3891 | 1 |
| PhD_Vol_trading_gl3v_harj/data/regen/gl3v/HARJ/OKNO2/O2.RAS.T2019_h22.parquet | 34b3be2747267b678bd72121be33c96fecc9a748b2882735d100717575e43a5a | 1 |
| PhD_Vol_trading_gl3v_harj/data/regen/gl3v/HARJ/OKNO2/O2.RAS.T2019_h5.parquet | fa517312ba6cfeb7bc3a137db135cab8c888145c7cc11addd528a921ed2f85b3 | 1 |
| PhD_Vol_trading_gl3v_harj/data/regen/gl3v/HARJ/OKNO2/O2.RAS.h1.full.parquet | 63d9b90a764332ebbe5bd9924a261409c3d13e55eb8be061dee7d287123544c2 | 1 |
| PhD_Vol_trading_gl3v_harj/data/regen/gl3v/HARJ/OKNO2/O2.RAS.h1.y2026.parquet | 9d0e00dd238b4a24b50b8809c0999b24314240da5085d2481e4582b5543be18f | 1 |
| PhD_Vol_trading_gl3v_harj/data/regen/gl3v/HARJ/OKNO2/O2.RAS.h22.full.parquet | 0b45b38b10155faaa9d198bf91e9180177726e17139e6e20d5fc26f561ba8fe8 | 1 |
| PhD_Vol_trading_gl3v_harj/data/regen/gl3v/HARJ/OKNO2/O2.RAS.h22.y2026.parquet | f43de2f697f003b1ea67237d78a4ccf285f0bb83785e9647095f9f2c731acff9 | 1 |
| PhD_Vol_trading_gl3v_harj/data/regen/gl3v/HARJ/OKNO2/O2.RAS.h5.full.parquet | f03f950d1878d004b17e39ec71d42fb3cbbf90ba5962bb9069658e136b6bbdd4 | 1 |
| PhD_Vol_trading_gl3v_harj/data/regen/gl3v/HARJ/OKNO2/O2.RAS.h5.y2026.parquet | 979df28b5ad28b402cd6fe133af9e759a8ce2be71b54672c760f63fed388331f | 1 |
| PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady/HARJ_K11.Jl15_T2019_h1.parquet | c3b626e2aace7a16da3e2ec1a2645df21e99cdf1e7ecdcaae0f7841059986096 | 1 |
| PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady/HARJ_K11.Jl15_T2019_h22.parquet | 5d04760692f6a3a144ea27cadbf2d69e73cff3d54363663e36a67169f748e20a | 1 |
| PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady/HARJ_K11.Jl15_T2019_h5.parquet | 943a477d894b4a338f6f015c9d67de9398ffedc09e0df26f8e51762f078bd366 | 1 |
| PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady/HARJ_K11.Jl15_h1.parquet | 44f79a9669a7e6905780a5e31299e17a326eb08827eb8305324896b1599c153b | 1 |
| PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady/HARJ_K11.Jl15_h22.parquet | 8584c5d62bf00c899e212d6ccd5550200165295470174ff25cd2fa19801945eb | 1 |
| PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady/HARJ_K11.Jl15_h5.parquet | 0eeddbad2152550688a68ace3d9f1d83628d42ea6cf3f3fdff09062882e31388 | 1 |
| PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady_2026/HARJ_K11.Jl15_Y2026_h1.parquet | 31ee44f9e2e744513582b6968b77df19c089531c9e727e14861143f4cfb0e820 | 1 |
| PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady_2026/HARJ_K11.Jl15_Y2026_h22.parquet | 6e2729a9f59d9fe88a0f0a4f7d7f1fef52e25cafeb092e304625f87281780c26 | 1 |
| PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady_2026/HARJ_K11.Jl15_Y2026_h5.parquet | 64c3e7f0334217679734be0db1fb16a594402e84df7db17aa4f1dd04faba0c2a | 1 |
| PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/h1/N.dev.parquet | 925bca6b3339eef583a466e23128340a91feb0d82c10df2b32c1fcdf4ba288f0 | 1 |
| PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/opora/OPORA_h1.parquet | 7abe5480137b06c90cfa413b04192c1ce5cdd8422ff69b22abaec10782468322 | 1 |
| PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/opora/OPORA_h22.parquet | 606d850f4ec11dcd1f1df4fa904ee07f4c3989b8af8742e3d87d322d335b05c3 | 1 |
| PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/opora/OPORA_h5.parquet | 0d634cefabad12842e59631702eeda3de0abb02e75f0df34aa618a0206e8f3ef | 1 |
| PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_T2019_h22.parquet | 5c47add9005f5e9f53b845f00d71e02d5d167edd9f3b38f979d4ea2383ba6148 | 1 |
| PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_full_h22.parquet | e03e2c0c23a8d252aa44a8edf9c53a3205f97984d4018d7b6450e3b26c4e4e95 | 1 |
| PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady/ryady_2026/LGBM_NH_Y2026_h22.parquet | 1fe80faa76adcd4cd482f1c78006d15ba187c2eb3cc785b9b6444916824273a9 | 1 |
| PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/opora_k14/opora_lxc62g_h1.parquet | 3a6165713deab7c626da94871d3b982686965bec94712b94ac6b7793b124a6b4 | 1 |
| PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/opora_k14/opora_lxc62g_h22.parquet | d7d9b9b520b2102c7f79e3b193d858b50597e3bf28a6f780adec653ef06db03b | 1 |
| PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/opora_k14/opora_lxc62g_h5.parquet | 508d146f4c125536098562d76f3f7f63f81c53385e68c8f5e3943abeddbec196 | 1 |
| PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/opora_k14/opora_st_h1.parquet | c6017b43d4131f4cfe3ce9c8159fe1ca80f3f880a69b91c067cd6c3558a6d4df | 1 |
| PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/opora_k14/opora_st_h22.parquet | a41e78524fdb9fce5e1503b5c0e3428dd170af7c0b17522950cbfd7adf5beb3f | 1 |
| PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/opora_k14/opora_st_h5.parquet | 5c9197d47053d395128cc2d5f7dc4e50d3bfe754505c78e87b45ee408723d4da | 1 |
| PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/ostatki/T28lxc62gv100 | b3f69f7ef25a78a27179ac51535eeaf71fbcb81a2fd3849b67a9cc0652dde517 | 17 |
| PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/ostatki/T28lxc62gv25 | 4a36071152672f6194544dc0eb7fbe78f0e47647a42af71d04bf2435c878b60d | 34 |
| PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/ostatki/T28st_0 | 3162fcf6e369043c13f16d14b8567363c1d4c52776cb9be80da6d06c4874d8db | 459 |
| PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet | 95321bce688416eea91da83525a3694a168911108e29785bf07f542489abc66e | 1 |
| PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/opora_lxc62g_h1.parquet | 52f6d7a8f829a3c83927fceffa33e3f34a4d61d555046c0e7b29ae49ad763a63 | 1 |
| PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/opora_lxc62g_h22.parquet | a8784000656e8af91f87ee8e09cc5b071558a82b282964324b5834ae5820ad07 | 1 |
| PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/opora_lxc62g_h5.parquet | b4a7b99e19e07643c105b123d4b7ea9aa118207c8a54dbb5e3aa3f9007126c10 | 1 |

## 4. Панели `data/regen/gl3v_gibrid/panel_r/`

| период | h | строк | v_m17 / f_harj | sha256 |
|---|---|---|---|---|
| full | 1 | 39492 | 39488 | 7fa6a6f58f5746d2cedcfa1c816eae437bc9e94aa3089ec8552f895aae90ccd9 |
| full | 5 | 39492 | 39488 | a7871b654d3ce926b793e03540fb4849a224daffa14158e86d494615ffbe4fbd |
| full | 22 | 39492 | 39488 | d8e2efe375ea8f4186a5e0f4f67b9efac0c094f6f61a91867416d93758173112 |
| T2019 | 1 | 8602 | 4284 | 12792b054010f4615fbf8b9cde5c1f6d5ba8c03f141eb07ba70ea79e867ae04e |
| T2019 | 5 | 8602 | 4284 | 7a66003421e202fc417f458eb35d65f9db11ca4533ac1e8c5f357c70be754552 |
| T2019 | 22 | 8602 | 4284 | faa37da1ba01700b231e1df5025c3e284e8408acb92844be48ad2091ba6696ea |
| Y2026 | 1 | 442 | 442 | 874ec86bb4e9be03a0797542ef34b75d4ecf18f5c70d8c7ceff9b1e41189047e |
| Y2026 | 5 | 374 | 374 | c6a4a6e788f6e0dbe03e2e45dae88345aa81a4abfeff62d18df19965b6072e28 |
| Y2026 | 22 | 85 | 85 | e7a6e8ae33d4145c089e2cf17f96ec28adf29f92142f2072333e86b2c6b67512 |
| PRED2017 | 1 | 8524 | 5372 | 10043a952b65de88c97293faef44e68cf95f89c5de12618d2f776541f429dfef |
| PRED2017 | 5 | 8524 | 5372 | 503baf1489bb772784b34ab8ecc421f116d7f5a79f80b7f6d8d7ff6ccd3456e3 |
| PRED2017 | 22 | 8524 | 5308 | 31f8c3e326e39cbd26286ae2c7f58e413bda1a8b41b06cc7527fa72dca508053 |

## 5. Чего нет

1. Прогнозов 2014 года и первой половины 2015 — ни у кого; K14 — с 01.10.2015 (квартальные якоря, лаг оценки 0–3 мес.), опоры XGBoost — с 05.01.2015.
2. У LightGBM, GRU, LSTM и деревьев XGBoost прогнозов до 2017 года нет: только валидационные строки 2016 (столбцы `*_nechisto`: деревья XGBoost, блок остановки LightGBM h1).
3. Опора `st` и форма опоры XGBoost за Y2026: остатков валидации якоря 2026 в файлах нет — готовой формы нет (для опоры XGBoost есть сырой ŷ → `f_xgb_opora_exp`); обучать для этого нельзя.
4. T2019 без числа источника: `f_harj_toch`, `f_gru`, `f_lstm`, `f_harc` (файлы T2019 есть, М17 в панели показан справочно); `f_harj_toch` h22 и `f_harc` h22 в T2019 — файла нет.
5. Даты публикации календаря выходных сессий и даты собраний акционеров в репозитории нет; решений по ставке за 2018–2024 файла нет (нужны только даты заседаний — они есть в `cbr.csv`).
6. HAR-C h1; прежний гибрид R14 и его слой K1s — не включены (в задании не названы; ряды гибридов не компоненты).

## 6. Отступления

- ↺ `f_st`: готового ряда в форме T2v нет; собран формулой T2v (xgbtik/st6_forms) из готовых файлов `opora_st_h*` (ŷ) и `ostatki/T28st_0` (остатки валидации). Обучения нет; М17 = источнику до 4 знаков. · откат: убрать столбец.
- ↺ `f_harc` h22: ряд источника сырой; КЛ1 применена кодом выпуска `kal.pit.factor` по закрытым парам (t⁺ ≤ d). Это калибровка уровня, а не обучение компоненты; М17 0,723096 = 0,7231. · откат: убрать h22 у `f_harc`.
- ↺ PRED2017: у опор форма exp(ŷ) (поправка s² для якорей до 2017 в файлах нет); HAR-C 2016 — без КЛ1. М17 этих столбцов сравнивать с формой версии нельзя.
- ↺ Проверка сдвига: критерий «максимум при s = 0» дополнен правилом плоского профиля (разница < 0,02) и подменой данных после d — для слабо информативных столбцов корреляция шумит.
- ↺ Прогнозы T2019 для `f_gru`, `f_lstm`, `f_harc` (h5), `f_harj_toch` (h1, h5) — из файлов `T2019/T2019.*` (отдельный прогон, столбец f_s0); `f_harj_ras`, `f_harj_k11`, `f_lgbm_bs` — файлы T2019 своих источников; `f_xgb_opora_exp`, `f_st`, `f_st_exp` — строки 2019 года общего прогона (как в записке XGBoost).
