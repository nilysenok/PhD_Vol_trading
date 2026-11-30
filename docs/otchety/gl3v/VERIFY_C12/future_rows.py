import csv, json, sys, io
CP = "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/c12mut/"
mode = sys.argv[1]
if mode == "row":
    p = CP + "docs/otchety/gl3v/REESTR.csv"
    rows = list(csv.reader(open(p, encoding="utf-8")))
    hdr = rows[0]
    print("header:", hdr, "строк", len(rows) - 1)
    last = dict(zip(hdr, rows[-1]))
    print("последняя:", last)
    # будущая регистрация чужого цикла (dev, reg) и ещё одна T4C12-подобная строка full
    new = dict(last)
    new.update(kind="reg", scope="dev", id="T9FUTURE.X1", h="1", time="2026-12-01T10:00:00")
    for r in (new,):
        rows.append([r.get(c, "") for c in hdr])
    new2 = dict(new)
    new2.update(id="T9FUTURE.X2", h="5")
    rows.append([new2.get(c, "") for c in hdr])
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows[-2:])
    with open(p, "a", encoding="utf-8", newline="") as f:
        f.write(buf.getvalue())
    print("добавлено 2 строки reg dev")
elif mode == "fix":
    for h in (1, 5, 22):
        p = CP + f"docs/otchety/gl3v/FIX/FIX_h{h}.json"
        j = json.load(open(p, encoding="utf-8"))
        j["release"] = 11
        for v in j["versions"]:
            if v.get("m17_dev"):
                v["m17_dev"] = v["m17_dev"] * 1.01
            if v["role"] == "exact" and h == 5:
                v["role"] = "extra:подмена"
        json.dump(j, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("FIX изменён: release 11, m17_dev ×1.01, роли exact h5 сняты")
