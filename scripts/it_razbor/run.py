"""IT_RAZBOR (Ж-298): одно воспроизведение синтетической части допуска IT (280 прогонов, seeds 94700–94979, k = 2) тем же кодом.
`wit_chk.syn` вызывается без `admit`/`freeze`/`lock-test` и без записей в боевые IT/GT; `wit_syn.make/ctrl/repeat` и `wit_core.pass_` оборачиваются записью (результат не меняется).
Порядок: sha кода и замыкания = ADMIT.json → расчёт → parquet по миру + манифест → побитная сверка (SVERKA.md). Несовпадение — СТОП (rc 3).
Запуск: OMP_NUM_THREADS=1 python3 -W ignore scripts/it_razbor/run.py | tee .../run.txt. Повторный запуск при существующем выходе — отказ."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import expit  # noqa: E402

from models_v2.s15 import de_e1_state as E1  # noqa: E402
from models_v2.s18 import wgt_core as K  # noqa: E402
from models_v2.s18 import wgt_syn as GS  # noqa: E402
from models_v2.s18 import wit_chk as C  # noqa: E402
from models_v2.s18 import wit_core as T  # noqa: E402
from models_v2.s18 import wit_syn as S  # noqa: E402

OUT = ROOT / "data/regen/harj_struct/IT_RAZBOR"
REP = ROOT / "docs/otchety/harj_struct/IT_RAZBOR"
ADM = ROOT / "docs/otchety/harj_struct/IT/ADMIT.json"
STDOUT0 = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/it/admit/admit.txt")
PREF = ("мир ", "A-NZ", "A-PURE", "A-CH", "A-B8", "диагностика ")
REC, EXTRA, CTX = [], [], {}


def _wx(path: Path, text: str) -> None:
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(text)


def build(ctx: dict, r: dict) -> dict:
    """Траектории одного прогона; побочная проверка: e и q из `repeat` = пересчёт по сохранённым рядам (побитно)."""
    m, c, o, inp, w, seed = ctx["m"], ctx["c"], ctx.get("o"), ctx["inp"], ctx["world"], ctx["seed"]
    n, s = len(m["Y"]), inp["s"]
    Fh = K.issue(m["Bt"], m["Ct"], np.full(n, 0.5), c["kappa"], c["on"])[1]
    Fo = K.issue(m["Bt"], m["Ct"], GS.pi_star(w, s), c["kappa"], c["on"])[1]
    chk = {"half": Fh, "or": Fo, "ctrl": c["F"]}
    if o is not None:
        chk["it"] = o["F"]
    for nm, F in chk.items():
        for key, fn in (("e", GS._e), ("q", GS._q)):
            val = fn(m["Fstar"], F) if key == "e" else fn(m["Y"], F)
            if val != r[key][nm]:
                EXTRA.append("%s seed %d %s[%s]: %r ≠ %r" % (w, seed, key, nm, val, r[key][nm]))
    if o is None:
        return dict(world=w, seed=seed, dates=None, pairs=None, c=r["c"])
    avail = np.asarray(E1.closed_date(inp["tp"], inp["d"]))
    ip = np.searchsorted(inp["d"], avail, side="left")
    if not (np.bincount(ip[o["n_it"] >= 0], minlength=n + 1)[:n] == o["n_new"]).all():
        EXTRA.append("%s seed %d: дни обработки пар ≠ n_new прохода" % (w, seed))
    dt = pd.DataFrame(dict(seed=seed, pos=np.arange(n), d=inp["d"], tp=inp["tp"], s=s, Bt=m["Bt"], Ct=m["Ct"], kappa=c["kappa"], on=c["on"], Fstar=m["Fstar"], Y=m["Y"], pi=o["pi"], pi0=o["pi0"], pi1=o["pi1"],
                            F_it=o["F"], F_issued=o["F_issued"], F_ctrl=c["F"], F_half=Fh, F_or=Fo, pi_ctrl=c["pi"], a0=o["a0"], a1=o["a1"], eta=o["eta"], n_new=o["n_new"]))
    pr = np.flatnonzero(o["n_it"] >= 0)
    ak = np.where(s[pr] == 0, o["a0"][ip[pr]], o["a1"][ip[pr]])
    pp = pd.DataFrame(dict(seed=seed, j=pr, i_proc=ip[pr], d_proc=inp["d"][np.minimum(ip[pr], n - 1)], k=s[pr], q=expit(o["u_q"][pr]), u_q=o["u_q"][pr], u_star=o["u_star"][pr], u_gt=o["u_gt"][pr], p_star=o["p_star"][pr],
                            alpha=ak, pi_next=o["pi_next"][pr], eta=o["eta_u"][pr], n_it=o["n_it"][pr]))
    return dict(world=w, seed=seed, dates=dt, pairs=pp, c=r["c"])


def install() -> dict:
    orig = dict(make=S.make, ctrl=S.ctrl, pass_=T.pass_, repeat=S.repeat)

    def w_make(world, inp, k, seed):
        m = orig["make"](world, inp, k, seed)
        CTX.update(world=world, seed=seed, m=m, inp=inp)
        return m

    def w_ctrl(*a):
        CTX["c"] = orig["ctrl"](*a)
        return CTX["c"]

    def w_pass(*a, **kw):
        CTX["o"] = orig["pass_"](*a, **kw)
        return CTX["o"]

    def w_repeat(inp, k, world, seed, step="it"):
        CTX.clear()
        r = orig["repeat"](inp, k, world, seed, step)
        REC.append(build(CTX, r))
        return r

    S.make, S.ctrl, T.pass_, S.repeat = w_make, w_ctrl, w_pass, w_repeat
    return orig


def flat(x, pre=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, "%s.%s" % (pre, k) if pre else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, "%s[%d]" % (pre, i))
    else:
        yield pre, x


def sverka(res: dict, bad: list, text: str, k: int) -> tuple:
    adm = json.loads(ADM.read_text(encoding="utf-8"))
    rows = []
    a, b = dict(flat(adm["result"], "result")), dict(flat(json.loads(json.dumps(res)), "result"))
    for key in list(a) + [x for x in b if x not in a]:
        rows.append((key, a.get(key, "—"), b.get(key, "—")))
    rows += [("fail.syn", adm["fail"].get("syn"), bad), ("k", adm["k"], k)]
    old = [ln for ln in STDOUT0.read_text(encoding="utf-8").splitlines() if ln.startswith(PREF)]
    new = [ln for ln in text.splitlines() if ln.startswith(PREF)]
    rows.append(("stdout: число строк", len(old), len(new)))
    rows += [("stdout[%d]" % i, x, y) for i, (x, y) in enumerate(zip(old, new))]
    nbad = [r for r in rows if not (type(r[1]) is type(r[2]) and r[1] == r[2])]
    return rows, nbad


def write_sverka(rows: list, nbad: list, note: str) -> None:
    L = ["# SVERKA — побитная сверка воспроизведения IT с `IT/ADMIT.json` и исходным stdout (Ж-298)", "", note, "", "Полей/строк сверено: %d; расхождений: %d." % (len(rows), len(nbad)), "",
         "float — `==` на значениях, `repr` обоих ниже; тип должен совпадать.", "", "| поле | исходное | восстановленное | равно |", "|---|---|---|---|"]
    esc = lambda v: repr(v).replace("|", "\\|")
    L += ["| %s | %s | %s | %s |" % (k, esc(x), esc(y), "да" if (type(x) is type(y) and x == y) else "**НЕТ**") for k, x, y in rows]
    _wx(REP / "SVERKA.md", "\n".join(L) + "\n")


def main() -> int:
    if OUT.exists() and any(OUT.iterdir()):
        print("отказ: %s уже содержит выход — повторный запуск не пишет" % OUT)
        return 2
    if (REP / "SVERKA.md").exists():
        print("отказ: SVERKA.md уже есть")
        return 2
    t0 = time.time()
    cur, adm = C._frozen(), json.loads(ADM.read_text(encoding="utf-8"))["sha256"]
    diff = [("%s: %s" % (p, f), adm[p].get(f), cur[p].get(f)) for p in ("files", "closure") for f in sorted(set(adm[p]) | set(cur[p])) if adm[p].get(f) != cur[p].get(f)]
    print("sha: files %d, closure %d, расхождений %d" % (len(cur["files"]), len(cur["closure"]), len(diff)))
    if diff:
        REP.mkdir(parents=True, exist_ok=True)
        write_sverka(diff, diff, "СТОП: sha кода/замыкания ≠ `ADMIT.json` до расчёта; расчёт не запускался.")
        return 3
    OUT.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)
    orig = install()
    buf, cfg = io.StringIO(), C.CFG["admit"]
    with contextlib.redirect_stdout(buf):
        bad, res = C.syn(cfg, C._tune_k())
    S.make, S.ctrl, T.pass_, S.repeat = orig["make"], orig["ctrl"], orig["pass_"], orig["repeat"]
    text = buf.getvalue()
    print(text, end="")
    man = dict(v="it-razbor-1", time_local=time.strftime("%Y-%m-%d %H:%M:%S %Z"), sec=round(time.time() - t0, 1), omp=os.environ.get("OMP_NUM_THREADS"), k=2, seeds={a: [b[0], b[-1]] for a, b in cfg.items()}, sha256=cur,
               inputs=C.P.snapshot(), runs=len(REC), c_raw={str(r["seed"]): r["c"] for r in REC if r["world"] == "b"}, extra_bad=EXTRA)
    for w in cfg:
        rs = [r for r in REC if r["world"] == w and r["dates"] is not None]
        pd.concat([r["dates"] for r in rs], ignore_index=True).to_parquet(OUT / ("%s_dates.parquet" % w), index=False)
        pd.concat([r["pairs"] for r in rs], ignore_index=True).to_parquet(OUT / ("%s_pairs.parquet" % w), index=False)
    rows, nbad = sverka(res, bad, text, 2)
    rows += [("доп.: e,q repeat = пересчёт по сохранённым рядам (расхождений)", 0, len(EXTRA))]
    nbad += [] if not EXTRA else [rows[-1]]
    man["sverka_ok"] = not nbad
    _wx(OUT / "MANIFEST.json", json.dumps(man, ensure_ascii=False, indent=1))
    write_sverka(rows, nbad, "СТОП: расхождения — разбор не выполняется." if nbad else "Все поля совпали; разбор разрешён.")
    print("сверка: %d полей, расхождений %d" % (len(rows), len(nbad)))
    for r in nbad[:20]:
        print("РАСХОЖДЕНИЕ %s: исходное %r, восстановленное %r" % r)
    print("прогонов %d, %.0f с" % (len(REC), time.time() - t0))
    return 3 if nbad else 0


if __name__ == "__main__":
    sys.exit(main())
