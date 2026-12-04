# H1-5.OBA — отметка dev-equal (лист В4-H1F, 04.12.2026)

Выполнен только `--dev-equal` (ворота не готовятся и не запускаются: ждёт «да» владельца на диапазон дня, вопрос Т4).

`python3 -m models_v2.gl3v.lgbm_h1f --dev-equal --cand H1-5.OBA --data-root /Users/nilysenok/Developer/PhD_Vol_trading_gl3v` → rc 0:
ok = True, max |Δ ln F| = 0.0 по chain / tr_raw / tr_es / tr_k1p / ens, ключи равны, побитно; М17 dev ансамбля 0.267819 (записано 0.267819); код `1635bf3754d93614a2a10ecd6095d2ecf10847549b0a509f87858696fcebfb39`.
Отметка: `data/regen/gl3v_lgbm/h1f/H1-5.OBA.DEV_EQUAL.json`. Бары M10 читались только dev-границей листа H1A (`begin < 2021-12-31`). `--gate` для H1-5.OBA отказывает до чтения данных: бары full не готовятся.
