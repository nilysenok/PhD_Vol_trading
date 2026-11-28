"""Р4-V2 п.2: листья US.L4 против max(2, round(n_U5/16)); признаки и прочие параметры против U5 (по метаданным)."""
import json
R = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/data/regen/gl3v/"
ok = True
for s in (42, 43, 44):
    u5 = json.load(open(R + "T3/T3c5.U5.full.h5.s%d.json" % s)); l4 = json.load(open(R + "U/Us.L4.h5.s%d.json" % s))
    u5s = json.load(open(R + "T3/T3c6.U5s.full.h5.s%d.json" % s))
    su, sl = u5["spec"], l4["spec"]
    print("seed", s, "ключи spec U5:", sorted(su), "| L4:", sorted(sl))
    hu, hl = su["hp_by_year"], sl["hp_by_year"]
    print(" годы U5", sorted(hu), "L4", sorted(hl))
    for y in sorted(hl):
        nu = hu[y]["num_leaves"]; exp = max(2, round(nu / 16)); got = hl[y]["num_leaves"]
        other = {k: (hu[y][k] == hl[y][k]) for k in hu[y] if k != "num_leaves"}
        print(f"  {y}: U5 {nu} -> ожидаемо {exp}, L4 {got}  {'OK' if exp == got else 'РАСХОЖДЕНИЕ'}; прочие HP равны: {all(other.values())}")
        ok &= exp == got and all(other.values())
    diff = {k: (su[k], sl[k]) for k in su if k != "hp_by_year" and su[k] != sl[k]}
    print(" прочие поля spec, различия U5 vs L4:", diff)
    print(" признаки равны U5:", u5["features"] == l4["features"], "число", len(l4["features"]), "; ES-блок (n_es) шаги L4", [t["n_es"] for t in l4["steps"]][:3], "U5", [t["n_es"] for t in u5["steps"]][:3])
    print(" n_fit L4 == U5:", [a["n_fit"] for a in l4["steps"]] == [a["n_fit"] for a in u5["steps"]], "; n_test равны:", [a["n_test"] for a in l4["steps"]] == [a["n_test"] for a in u5["steps"]])
    print(" деревья L4 (среднее/мин/макс):", sum(t["n_trees"] for t in l4["steps"]) / len(l4["steps"]), min(t["n_trees"] for t in l4["steps"]), max(t["n_trees"] for t in l4["steps"]))
    print(" max leaves L4 :", max(v["num_leaves"] for v in hl.values()), " min:", min(v["num_leaves"] for v in hl.values()))
print("ВСЕ листья/HP по правилу:", ok)
