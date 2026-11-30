import subprocess, sys, os, json, time, shutil
CP = "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/c12mut"
PK = CP + "/models_v2/gl3v/t4c12/"
OUT = "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/5860d56f-8331-4806-86c5-623230a34556/scratchpad/v12/mut_results.json"
TESTS = ["tests/test_gl3v_t4c12_known.py", "tests/test_gl3v_t4c12_mut_pit.py", "tests/test_gl3v_t4c12_mut_rule.py", "tests/test_gl3v_t4c12_mut_reg.py", "tests/test_gl3v_t4c12_full.py"]

M = [
 ("M1a", "kadr12.py", 'fr["p5"], ok = p5_on(fr["key"], scope)', 'fr["p5"], ok = p5_on(fr["key"].assign(date=fr["key"]["tp"]), scope)'),
 ("M2a", "kadr12.py", 'fr["l5"], fr["n_fill"] = fr["p5"] - fr["b0"], int((~ok).sum())', 'fr["l5"], fr["n_fill"] = fr["p5"], int((~ok).sum())'),
 ("M2b", "kadr12.py", 'fr["l5"], fr["n_fill"] = fr["p5"] - fr["b0"], int((~ok).sum())', 'fr["l5"], fr["n_fill"] = fr["p5"] - fr["hg"] if "hg" in fr else fr["p5"] - fr["b0"], int((~ok).sum())'),
 ("M3a", "kadr12.py", "    if got != PIN[name]:", "    if False:"),
 ("M4a", "kadr12.py", 'fr["x13"] = fr["X"][:, [fr["cols"].index(c) for c in FE.HG_COLS]]', 'fr["l5"] = np.where(ok, fr["l5"], 0.0)\n    fr["x13"] = fr["X"][:, [fr["cols"].index(c) for c in FE.HG_COLS]]'),
 ("M5a", "ser12.py", 'fr["l5"] if l5 is None else l5, fr["tk"], fr["d"], SHIFT, fill=np.nan)', 'fr["l5"] if l5 is None else l5, fr["tk"], fr["d"], 251, fill=np.nan)'),
 ("M5b", "ser12.py", 'return ST.shifted(fr["l5"] if l5 is None else l5, fr["tk"], fr["d"], SHIFT, fill=np.nan)', 'return np.roll(fr["l5"] if l5 is None else l5, SHIFT)'),
 ("M5c", "ser12.py", '"HGTp": lambda: hgt(fr, shift_l5(fr))', '"HGTp": lambda: walk(fr, np.roll(np.column_stack([fr["x13"], fr["l5"]]), 252, axis=0))'),
 ("M6a", "ser12.py", "pd.Series(x[i]).shift(1).rolling(win", "pd.Series(x[i]).rolling(win"),
 ("M6b", "ser12.py", "out[i] = pd.Series(x[i]).shift(1).rolling(win, min_periods=minp).mean().to_numpy()", "out[i] = np.nanmean(x)"),
 ("M6c", "ser12.py", "SHIFT, MINP = 252, 60", "SHIFT, MINP = 252, 1"),
 ("M7a", "walk12.py", "GBM_P = F.GBM_P\n", 'GBM_P = F.GBM_P | {"seed": 43}\n'),
 ("M7b", "walk12.py", "TREES = F.TREES\n", "TREES = tuple(t for t in F.TREES if t != min(F.TREES))\n"),
 ("M8a", "walk12.py", "W.RSpec(embargo=h)", "W.RSpec(embargo=0)"),
 ("M8b", "walk12.py", "for T, V in W.blocks_of(d, tp, P, W.RSpec(embargo=h)):", "for T, V in ((np.concatenate([T_, V_]), V_) for T_, V_ in W.blocks_of(d, tp, P, W.RSpec(embargo=h))):"),
 ("M9a", "walk12.py", "GBM_P = F.GBM_P\n", 'GBM_P = F.GBM_P | {"num_leaves": 8}\n'),
 ("M9b", "kadr12.py", 'fr["x13"] = fr["X"][:, [fr["cols"].index(c) for c in FE.HG_COLS]]', 'fr["x13"] = fr["X"][:, [fr["cols"].index(c) for c in reversed(FE.HG_COLS)]]'),
 ("M10a", "ser12.py", '"rn1": -1,', '"rn1": 1,'),
 ("M10b", "ser12.py", "mb + [0]", "mb + [1]"),
 ("M10c", "ser12.py", "MB = list(MONO)", "MB = list(MONO)[:5]"),
 ("M11a", "stat12.py", "B_BOOT, LEVEL = S9.LOSS_MAX, S9.UPPER_MAX, 2000, 0.9", "B_BOOT, LEVEL = S9.LOSS_MAX, S9.UPPER_MAX, 2000, 0.95"),
 ("M11b", "stat12.py", "S9.LOSS_MAX, S9.UPPER_MAX, 2000", "S9.LOSS_MAX, 2.0, 2000"),
 ("M11c", "calc12.py", 's8 = S.simp(fr["key"], 22, ser[exact], ser["HS22ss"])', 's8 = S.simp(fr["key"], 22, ser["HS22s"], ser["HS22ss"])'),
 ("M12a", "ser12.py", '"F5s": ST.f5c(p5s, fr["hh"])', '"F5s": ST.f5c(0.5 * fr["f0"] + 0.5 * fr["lr2"], fr["hh"])'),
 ("M13a", "ser12.py", '"HS22s": (2.0 * m(fr["xkc"]) + fr["p5"]) / 3.0', '"HS22s": (m(fr["xkc"]) + 2.0 * fr["p5"]) / 3.0'),
 ("M13b", "ser12.py", '"HS22s": (2.0 * m(fr["xkc"]) + fr["p5"]) / 3.0', '"HS22s": (2.0 * m(fr["xk3"]) + fr["p5"]) / 3.0'),
 ("M13c", "ser12.py", '"HS22ss": (2.0 * m(fr["xkc"]) + fr["p5s"]) / 3.0', '"HS22ss": (2.0 * m(fr["xkc"]) + fr["p5"]) / 3.0'),
 ("M14a", "calc12.py", 'exact = "HS22s" if s7["pass"] and m["HS22s"] < m["B0"] else "B0"', 'exact = "HS22s" if s7["pass"] else "B0"'),
 ("M14b", "calc12.py", 'exact = "HS22s" if s7["pass"] and m["HS22s"] < m["B0"] else "B0"', 'exact = "HS22s" if s7["pass"] and m["HS22s"] > m["B0"] else "B0"'),
 ("M14c", "calc12.py", 'simple = "HS22ss" if (f5s_pass and s8["pass"])', 'simple = "HS22ss" if (s8["pass"])'),
 ("M14d", "calc12.py", 'exact = "F5s" if s["pass"] and sc_m["F5s"] < sc_m["B0"] else "B0"', 'exact = "F5s" if s["pass"] else "B0"'),
 ("M15a", "reg12.py", 'if any(r["kind"] == "res" and r["id"].startswith(PREFIX) for r in reestr.read(path)):', "if False:"),
 ("M15b", "reg12.py", 'return len({(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["scope"] == "dev" and r["id"].startswith(PREFIX) and not r["id"].endswith(".B0")})', 'return len([r for r in reestr.read(path) if r["kind"] == "reg"])'),
 ("M15c", "reg12.py", 'if len(set(pairs)) != len(pairs):', 'if False:'),
 ("M2c", "kadr12.py", '        fr["hg"] = u["series"]["F"]', '        fr["hg"] = u["series"]["F"]\n        fr["l5"] = fr["p5"] - fr["hg"]'),
 ("M16b", "rep12.py", "bad = R9.sync(out, chk, DOC)", "bad = R9.sync(out, False, DOC)"),
 ("M15d", "reg12.py", ' and not r["id"].endswith(".B0")})', '})'),
 ("M11d", "stat12.py", "B_BOOT, LEVEL = S9.LOSS_MAX, S9.UPPER_MAX, 2000, 0.9", "B_BOOT, LEVEL = S9.LOSS_MAX, S9.UPPER_MAX, 500, 0.9"),
 ("M16a", "rep12.py", 'upto = {(r["id"], r.get("h")) for r in rows[: own[-1] + 1] if', 'upto = {(r["id"], r.get("h")) for r in rows if'),
]

only = sys.argv[1:]
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for mid, fn, old, new in M:
    if only and mid not in only:
        continue
    if mid in res and not only:
        continue
    p = PK + fn
    src = open(p, encoding="utf-8").read()
    if old not in src:
        res[mid] = dict(status="ANCHOR_NOT_FOUND"); json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1); print(mid, "якорь не найден"); continue
    open(p, "w", encoding="utf-8").write(src.replace(old, new, 1))
    t = time.time()
    try:
        r = subprocess.run(["python3", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "--no-header", "-W", "ignore"] + TESTS, cwd=CP, capture_output=True, text=True, timeout=420,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2"))
        tail = (r.stdout + r.stderr).strip().splitlines()
        fails = [l for l in tail if l.startswith("FAILED") or l.startswith("ERROR")]
        res[mid] = dict(status="CAUGHT" if r.returncode != 0 else "NOT_CAUGHT", rc=r.returncode, first=fails[:2], last=tail[-1][:200] if tail else "", sec=round(time.time() - t))
    except subprocess.TimeoutExpired:
        res[mid] = dict(status="TIMEOUT")
    finally:
        open(p, "w", encoding="utf-8").write(src)
    json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
    print(mid, res[mid]["status"], res[mid].get("first"), res[mid].get("sec"), flush=True)
