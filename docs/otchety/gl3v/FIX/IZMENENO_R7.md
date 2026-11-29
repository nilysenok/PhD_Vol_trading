# Выпуск FIX R7: изменённые итоговые файлы (Р5-FIXR7, толкование (109), для повторной проверки (106))

Канал гибрида h5 — `T4C7H5.ANC` (C7 ANC: ядро HAR-C + якорь ML, КЛ1), принят на dev; М17 full шкалы О 0,6166 (dev 0,3682). Резерв HAR-C (0,6106) — справочная строка, не достижение гибрида (47). Каналы h1, h22 и роли самостоятельных моделей не менялись.

Снимок sha256 (первые 12 знаков) до и после пересборки `stat → tab3 → fig4 → svod → pres → cov`. Проверено 51 файл итоговых групп (`TAB_ITOG_3.*`, `TAB_ITOG_B*`, `FIG_ITOG_3.*`, `PRES/SLAJD_*`, `PRES_INDEX`, `ORIGINAL`); изменено 21, остальные 30 побитно прежние (в том числе все `FIG_ITOG_3.6` и `TAB_ITOG_3.4`, `3.9`, `3.10` и `ORIGINAL.md`).

| файл (от `docs/otchety/gl3v/`) | sha до | sha после |
|---|---|---|
| FIG/FIG_ITOG_3.8.csv | a6dbc1766780 | 5df14425bb79 |
| FIG/FIG_ITOG_3.8.png | c4aaa7f8cf19 | 4badd9bf7be0 |
| PRES/PRES_INDEX.md | 6fef12ffc11b | cb36ce2e8ac7 |
| PRES/SLAJD_13.md | 74f07ace5931 | 6629d4050543 |
| PRES/SLAJD_14.md | 4cf6f0ac4dc1 | 6f5a0a3e92ca |
| PRES/SLAJD_16.md | 4fd5a387b628 | 16d489bc19ad |
| PRES/SLAJD_25.md | e31201043f37 | 814fe242ffd2 |
| PRES/SLAJD_3.md | e378cb90fce0 | 911985039176 |
| PRES/SLAJD_4.md | a3db0e5862c9 | 8de7e672acf7 |
| PRES/SLAJD_5.md | b85605118312 | a788eef9062b |
| PRES/SLAJD_7.md | 8a6031f45ab6 | d35492844773 |
| TAB/TAB_ITOG_3.5.md | 309379e5e40c | 497f2434ea77 |
| TAB/TAB_ITOG_3.6.csv | b1fc076a0582 | 0f754fcadf9a |
| TAB/TAB_ITOG_3.6.md | fc3744d838f5 | cc53e69fb210 |
| TAB/TAB_ITOG_3.7.csv | 026000dd8550 | a986ebd817a0 |
| TAB/TAB_ITOG_3.7.md | 5b61ef6faf01 | 857326b5ce3b |
| TAB/TAB_ITOG_3.8.csv | 08d9ada52be7 | 9880d91b1c24 |
| TAB/TAB_ITOG_3.8.md | ed8b6daf5b18 | e082ed469d67 |
| TAB/TAB_ITOG_3.8_63.csv | 6d32d8c3bc49 | 4ec0cd4eef6c |
| TAB/TAB_ITOG_B8_TICKERS.csv | 509b0e47d5bb | c59d714ae589 |
| TAB/TAB_ITOG_BLOCKS.md | 384aee0956ff | 9189f5d38b1c |

Прочие пересобранные выходы (вне снимка): `STAT/FINAL*` (в том числе новый `FINAL_ZH7.csv` — справочная строка резерва), `NI_FIX`, `DM_TEKUSHCHIE`, `SVOD/SVOD.md`, `COVERAGE/*`, `TAB/T2019/*` (только шапка `T2019.md`), `FIX/FIX_h{1,5,22}.json` (архив прежних — `FIX/arhiv/*_e62e88e7.json`).

Новый производный файл: `data/regen/gl3v/T4/T4C7H5.ANC.full_h5.parquet` (39 488 строк; ряд из `T4C7H5.full_h5_O.pkl`, генератор `stat/c7h5.py`).
