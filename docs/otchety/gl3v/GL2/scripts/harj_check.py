"""G3: у каждой версии HAR-J есть формула из источника; «нет источника» называется явно."""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build  # noqa: E402
import lib  # noqa: E402


def check():
    n = with_formula = 0
    nosrc, bad = [], []
    for h in lib.HS:
        for role in ("exact", "simple"):
            for v in lib.pick(h, "HAR-J", role):
                n += 1
                f = build.FORMULA.get(v["series_id"])
                if f:
                    with_formula += 1
                    # формула должна согласоваться с решением в манифесте: КЛ0 <-> нет слоя КЛ; КЛ1 <-> калибровка
                    if v["kl"] == "KL1" and "калибровк" not in f:
                        bad.append("%s: КЛ1, а в формуле нет калибровки" % v["series_id"])
                    if v["kl"] == "KL0" and "калибровк" in f and "без калибровки" not in f and "слоя КЛ нет" not in f:
                        bad.append("%s: КЛ0, а в формуле калибровка" % v["series_id"])
                    dec = (v.get("r4") or {}).get("decision", "")
                    m = re.search(r"(\d+) параметр", dec)
                    if m and int(m.group(1)) not in (int(v["n_inputs"]), int(v["n_inputs"]) + 1):
                        bad.append("%s: параметров в решении %s, входов %s" % (v["series_id"], m.group(1), v["n_inputs"]))
                else:
                    nosrc.append(v["series_id"])
    return n, with_formula, nosrc, bad


if __name__ == "__main__":
    n, wf, nosrc, bad = check()
    print("версий %d, с формулой %d, «нет источника» %d (%s); расхождений %d%s" % (n, wf, len(nosrc), ", ".join(nosrc) or "—", len(bad), (": " + "; ".join(bad)) if bad else ""))
    sys.exit(1 if bad or nosrc else 0)
