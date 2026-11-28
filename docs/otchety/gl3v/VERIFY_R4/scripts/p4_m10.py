"""Р4-V п.4: SHA трёх случайных файлов баров; фильтр чтения < 2026-01-01; счётчики по годам vs M10_2022_2025.md. Строки 2026 не читаются и не печатаются."""
import hashlib, random, sys, json
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.dataset as ds
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
sys.path.insert(0, R)
sha = pd.read_csv(R + "docs/otchety/gl3v/DATA/M10_2022_2025_SHA.csv").set_index("ticker")
tick = sorted(sha.index)
pick = random.Random(20261128).sample(tick, 3)
print("выбор:", pick)
CUT = pd.Timestamp("2026-01-01")
for t in pick:
    p = R + f"data/iss_check/bars_10m_full/{t}.parquet"
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    print(t, "sha", h == sha.loc[t, "sha256"], h[:16], "bytes", len(open(p, "rb").read()) == sha.loc[t, "bytes"])
    # независимое чтение только begin<2026 (фильтр на уровне датасета)
    b = ds.dataset(p).to_table(columns=["begin"], filter=ds.field("begin") < CUT).to_pandas()
    y = b.begin.dt.year.value_counts().sort_index()
    print("   n(<2026)", len(b), "max begin", b.begin.max(), "строк ≥2026 после фильтра:", int((b.begin >= CUT).sum()),
          "2022-25 по годам", {int(k): int(v) for k, v in y.items() if k >= 2022})
# боевой путь: c1_m10.load_main
from models_v2.gl3v.t4 import c1_m10 as M
print("END", M.END, "CUT", M.CUT)
for t in pick:
    main, allb = M.load_main(t)
    print(t, "load_main: max begin (все бары)", allb.begin.max(), "main max", main.begin.max(), "строк ≥ CUT:", int((allb.begin >= M.CUT).sum()))
# sha кода склада: json склада ≟ sha c1_m10 + wa_filt
from models_v2.s18 import wa_filt as WF
h = hashlib.sha256()
for p in (M.__file__, WF.__file__):
    h.update(open(p, "rb").read())
js = json.load(open(R + "data/regen/gl3v/T4/C1_m10_tables.full.json"))
print("code_sha склада == текущий:", h.hexdigest() == js["code_sha256"], "max_date склада", js["max_date"], "rows", js["rows"])
