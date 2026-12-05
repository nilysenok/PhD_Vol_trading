"""G2: чтения. (1) сводка журнала аудит-хука READS_F14.jsonl (все open() файлов проекта скриптами проверки) — пути только из списка разрешённых, запретных подстрок нет;
(2) отказы: бары с границей > 2026-03-02, панель с границей > 2026-03-02, запретный путь под аудит-хуком — исключение; (3) журнал чтений баров (пакетов на бумагу)."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/F14")
import collections
import json
import subprocess
from pathlib import Path

import pandas as pd

import bars14 as B
import pc14 as pc

HERE = Path("docs/plany/lgbm/proverka/F14")
ALLOWED = ("PhD_Vol_trading_gl3v/moex_volatility/data/features/features_all.parquet", "PhD_Vol_trading_gl3v/data/regen/features_pit_v3.parquet",
           "PhD_Vol_trading_gl3v/data/regen/gl3v/UPR8/UPR8.LG5.GF175_dev_s", "PhD_Vol_trading_gl3v/data/regen/gl3v/UPR8/UPR8.LG5.GF175_add_s",
           "PhD_Vol_trading_gl3v/data/regen/gl3v/T3/T3c5.F2f.full.h1.s0.parquet", "PhD_Vol_trading_gl3v/data/regen/gl3v/T3/T3c5.RG4f.full.h1.s",
           "PhD_Vol_trading_gl3v/data/iss_check/bars_10m_full/", "PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/h5a/H5-7.SREZ.full.h5.parquet",
           "PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/h1g/", "PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/h1f/H1-5.VOL.full", "PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/t19/H1-5.OBA.t19",
           "PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/vorota/", "PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/F14/", "PhD_Vol_trading_gl3v_lgbm/moex_volatility/data/prepared/config.json",
           "PhD_Vol_trading_gl3v_lgbm/moex_volatility/models/lightgbm/params_h1.json", "PhD_Vol_trading_gl3v_lgbm/hashtable_class_helper.pxi", "PhD_Vol_trading_gl3v_lgbm/index.pyx")
rows = [json.loads(x) for x in (HERE / "READS_F14.jsonl").read_text().splitlines()]
paths = collections.defaultdict(set)
for r in rows:
    paths[r["path"].replace("/Users/nilysenok/Developer/", "")].add(r["script"])
bad = [p for p in paths if not any(p.startswith(a) for a in ALLOWED)]
forb = [p for p in paths if any(k in p for k in ("fwd", "OTL", "PROTOKOL_OTLOZH", ".env"))]
print(f"записей журнала {len(rows)}, уникальных путей {len(paths)}, скриптов {len({r['script'] for r in rows})}; вне списка разрешённых: {bad}; запретных подстрок: {forb}")
for p in sorted(paths):
    if "proverka/F14" not in p:
        print("  ", p, sorted(paths[p]))
print("(pyx/pxi — служебные имена из трассировки pandas, не данные; бары открываются нативным ридером pyarrow, хук их не видит — см. журнал пакетов ниже)")
ok = not bad and not forb
# отказы
for what, fn in (("бары с границей 2026-03-03", lambda: B.load_bars("SBER", pd.Timestamp("2026-03-03"))), ("панель с границей 2026-03-03", lambda: pc.read_panel(pd.Timestamp("2026-03-03"))),
                 ("источник входов с границей 2026-03-03", lambda: pc.source(pd.Timestamp("2026-03-03")))):
    try:
        fn()
        print("ОТКАЗА НЕТ:", what)
        ok = False
    except AssertionError:
        print("отказ сработал:", what)
scr = pc.SCR / "forbidden_open.py"
scr.write_text('open("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v/data/regen/gl3v/x_OTL_probe.parquet")\n')
r = subprocess.run([sys.executable, str(HERE / "audit14.py"), str(scr)], capture_output=True, text=True)
hit = "PermissionError" in r.stderr
print("аудит-хук: открытие пути с «OTL» →", "PermissionError до открытия" if hit else f"НЕ отказано: {r.stderr[-200:]}")
ok &= hit
# журнал чтений баров: пакетов на бумагу (последний пакет обрезается по begin < 2026-03-02 до выхода в память)
b = pc.SCR / "b1.log"
print("журнал баров (b1): ", (b.read_text().splitlines()[0] if b.exists() else "нет"))
print("G2", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
