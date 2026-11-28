"""Р4-V2 п.3: состав снимка TAB3 — файлы рекомендованных версий и серий M7."""
import json, hashlib
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/docs/otchety/gl3v/TAB/"
s = json.load(open(R + "TAB3_SNAPSHOT.json"))
print("ключи верхнего уровня:", list(s))
for h, v in s["fix"].items():
    for x in v["versions"]:
        if x.get("recommended"):
            print("h", h, x["model"], x["series_id"], x["kl"], x["files"], x.get("m17_full_cal"))
for k in s:
    if k != "fix":
        print(k, json.dumps(s[k], ensure_ascii=False)[:1500])
print("sha TAB3_SNAPSHOT.json", hashlib.sha256(open(R + "TAB3_SNAPSHOT.json", "rb").read()).hexdigest())
