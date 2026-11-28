import json
d = json.load(open("/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/FIX/FIX_h1.json", encoding="utf-8"))
for v in d["versions"]:
    print(v["model"], v["series_id"], v["kl"], "rec", v.get("recommended"), "role", v.get("role"), v["r4"]["roles"], [p.split("/")[-1] for p in v["series"]])
