"""Р5-VER6: структура рядов D1 h5 и T3S2.R2 (только чтение)."""
import w1_core as C

for sid in ("T2S2.D1", "T3S2.R2"):
    v = C.ver(5, sid)
    print(sid, "m17_full_cal", v["m17_full_cal"], "raw", v["m17_full_raw"], "kl", v["kl"], "numbers_source", str(v.get("numbers_source"))[:200])
    for p in v["series"]:
        d = C.rd(p)
        print("  ", p.split("/")[-1], d.shape, list(d.columns), d.date.min().date(), d.date.max().date(), "дублей ключа", int(d.duplicated(["date", "ticker"]).sum()))
