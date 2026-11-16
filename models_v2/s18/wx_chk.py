"""W9-X, проверки до расчёта и единственный скрипт допуска (карточка `docs/otchety/harj_struct/W9/X/CARD.md`, разд. 7–9; гейты `W9/X/GATES.md`; seeds — `W9/X/SEEDS.md`). Образец — `ws_chk`, `wu_chk` (их код не меняется).
Только синтетика над F_A: реальные календарь, F_A (W1-A1), S-RCK и состояние склада K; RV_syn = F_A·exp(ε) (`wk_syn.null`, `ws_syn.redist`, `ws_syn.bias` над кадром `wu_walk.load`).
Реальная RV t⁺ сразу заменяется NaN (`_D`): ни подгонки, ни потерь на ней. На реальных датах — только сверка сохранённых параметров W8-U1 / W8-U1e (без rv и F) и вложение на пустом пуле.
- `--pre` (seeds разработки 69300…69303): inputs, act (как `wu_chk`), src (источник b̂), reg (черновик ролей), nest (вложения), level (свойство mean_T A = 1 после обрезки, мутанты),
  q2dup (лемма: переобучение под ограничением = нормировка), pit (боевой `wx_walk.walk`), shift (W9-U1ne), scan (`w1_guard.team_scan("X")`).
- `--smoke` — тот же код условий допуска на seeds разработки (69310…69359, 69400…69419, 69450…69459); проверка исполнимости, **не допуск**, ничего не пишет.
- `--lock-test` — замок и единственность допуска на временных путях scratchpad `w9/x/lock/` с seeds разработки; боевые `W9/X/ADMIT.*` не трогаются.
- `--admit` — **один запуск после «зафиксировано»**: при наличии `W9/X/ADMIT.lock` или `ADMIT.json` — отказ до расчёта; без подключения W9 в таблице волн — отказ до расчёта;
  иначе замок (`"v": "wx-lock-1"`: время, seeds, sha файлов и замыкания) пишется до первого расчёта и не снимается; затем всё из `--pre` + условия допуска на seeds 57000…; результат — `ADMIT.json`.
Условия допуска (все обязательны; проверяется процедура W9-U1n; W9-U1ne — та же процедура, проверяется вложением и сдвигом):
  A-B8: средняя цена W9-U1n к F_A на активных датах вне маски по 5 реализациям нуля (57000…57004) ≤ 0,50 %;
  A-B8w: то же среднее по 50 (57000…57049) ≤ 0,50 %; разброс — sd, sd среднего 5, 10 групп по 5 (число > 0,50 %, min, max) — только печать и файл, не условие;
  A-NZ: мир перераспределения над F_A (условный эффект нулевого среднего множителя, 57100…57119): доля выигрыша оракула по средним QLIKE ≥ 0,40 и QLIKE(U1n) < QLIKE(F_A);
  A-SH: там же R²_shape = 1 − Var(ln A − ln A*)/Var(ln A*), среднее по реализациям ≥ 0,50, и min по реализациям sd(ln A)/sd(ln A*) ≥ 0,25 (обнуление поправки — провал);
  A-F: F > 0 и конечен во всех прогонах; плюс всё из `--pre`.
  Справочно (не условие): W8-U1 на тех же мирах; мир постоянного смещения A (δ = −0,05, 57200…57209) — ошибка уровня у U1n и U1 (раскрытие: нормировка смещение A не исправляет).
Запуск: python3 -W ignore -m models_v2.s18.wx_chk --pre | --smoke | --lock-test | --admit"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_guard as GU  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import w1_reg_w2 as RW2  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_model as M  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wp_walk as W  # noqa: E402
from models_v2.s18 import wq_model as QM  # noqa: E402
from models_v2.s18 import ws_model as SM  # noqa: E402
from models_v2.s18 import ws_syn as SS  # noqa: E402
from models_v2.s18 import ws_walk as SW  # noqa: E402
from models_v2.s18 import wu_chk as UC  # noqa: E402
from models_v2.s18 import wu_walk as UW  # noqa: E402
from models_v2.s18 import wx_walk as XW  # noqa: E402

OUTD = WKD.ROOT / "docs/otchety/harj_struct/W9/X"
ADMIT, LOCK = OUTD / "ADMIT.json", OUTD / "ADMIT.lock"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w9/x")
B8_MAX, NZ_MIN, SH_MIN, SD_MIN = 0.50, 0.40, 0.50, 0.25
TOL_SAME, TOL_PROP, TOL_DIFF, TOL_MUT = 1e-12, 1e-12, 1e-8, 1e-6
PRE_NULL, PRE_RED, PRE_PIT, PRE_BIAS = XW.PRE_NULL, XW.PRE_RED, 69302, 69303
CFG = {
    "admit": dict(null=tuple(range(57000, 57050)), red=tuple(range(57100, 57120)), bias=tuple(range(57200, 57210))),
    "smoke": dict(null=tuple(range(69310, 69360)), red=tuple(range(69400, 69420)), bias=tuple(range(69450, 69460))),
    "lock": dict(null=tuple(range(69460, 69465)), red=tuple(range(69470, 69472)), bias=tuple(range(69480, 69482))),
}
N_B8 = 5
ROLES = {"W9-U1n": "main", "W9-U1ne": "ctrl"}
FILES_FIX = ["models_v2/s18/wx_walk.py", "models_v2/s18/wx_chk.py"] + \
            ["docs/otchety/harj_struct/W9/X/%s" % f for f in ("CARD.md", "DIFF.md", "REG.json", "GATES.md", "SEEDS.md", "RISKS.md")]
_C = {}


def _D() -> dict:
    """Реальные календарь, F_A (F0), S-RCK (FR) и состояние; поле rv — NaN (реальная RV t⁺ не участвует ни в одном расчёте)."""
    if "D" not in _C:
        _C["D"] = XW._syn_frame()
    return _C["D"]


def _sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def snapshot(outd: Path = OUTD, skip=(ADMIT.name, LOCK.name)) -> dict:
    ds = [WK.OUT, UW.Q2_PATH.parent, UW.A_PATH.parent, UW.OUT, SW.OUT, WKD.ROOT / "docs/otchety/harj_struct/W8/U", WKD.ROOT / "docs/otchety/harj_struct/W8/S", XW.OUT]
    fs = [REG.CKPT, REG.TRIALS, WFD.RCK] + [p for d in ds if d.exists() for p in sorted(d.rglob("*")) if p.is_file()]
    fs += [p for p in sorted(outd.glob("*")) if p.is_file() and p.name not in skip]
    out = {str(p): _sha(p) for p in fs}
    out["выходы W9/X существуют"] = str(XW.OUT.exists())
    return out


def closure() -> dict:
    """sha256 замыкания импортов из репозитория (модули `models_v2/**` в sys.modules) + склад K + rck + W1-A1 + W6-Q2 + W8-U1 + W8-U1e."""
    base = WKD.ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, WKD.ROOT): _sha(WKD.ROOT / os.path.relpath(f, WKD.ROOT)) for f in fs}
    out.update({os.path.relpath(p, WKD.ROOT): _sha(p) for p in (WKD.OUT, WFD.RCK, UW.A_PATH, UW.Q2_PATH) + tuple(f for f, _ in XW.SRC.values())})
    return out


def _run(D: dict, var: str, pool=None, src=None) -> pd.DataFrame:
    if var in XW.VARS:
        return XW.assemble(D, var, XW.walk(D, var, pool, src))
    return UW.assemble(D, var, UW.walk(D, var, pool))


def _act(df: pd.DataFrame) -> np.ndarray:
    return (df["active"] & ~df["masked"]).to_numpy()


def _worlds(D: dict) -> tuple:
    return (("нуль %d" % PRE_NULL, KS.with_rv(D, KS.null(D, PRE_NULL))), ("перераспределение %d" % PRE_RED, KS.with_rv(D, SS.redist(D, PRE_RED))),
            ("смещение %d" % PRE_BIAS, KS.with_rv(D, SS.bias(D, PRE_BIAS))))


def k_inputs() -> list:
    bad = UC.k_inputs()     # rck, списки дат, W1-A1, W6-Q2, склад K, F_A = S-RCK на 649 / 1549 датах
    for k, (f, sha) in XW.SRC.items():
        got = WFD.sha_file(f)
        print("inputs: источник b̂ %s — %s sha %s… (зафиксирован %s…): %s" % (k, f.name, got[:12], sha[:12], got == sha))
        bad += [] if got == sha else ["sha %s ≠ зафиксированному" % f.name]
    return bad


def k_src() -> list:
    """Источник b̂ на реальных датах — сохранённые W8-U1 / W8-U1e (без rv и F): k + clip(X b̂) = сохранённый ln A побитно; в синтетике b̂ прохода W9 = `wu_walk.walk` побитно (и sha T, X)."""
    D, bad = _D(), []
    for v in XW.VARS:
        src = XW.params_saved(D, v)
        b = XW.src_bad(D, v, src)
        na = sum(s["active"] for _, _, s in src)
        print("src: %s ← %s: активных месяцев %d; n_pool, n_train, nclip и k + clip(X_R b̂; min_T, max_T) = сохранённому ln A побитно: %s" % (XW.VARS[v]["id"], XW.SRC[XW.VARS[v]["src"]][0].name, na, not b))
        bad += ["%s: %s" % (v, x) for x in b[:5]]
    for name, Ds in _worlds(D)[:2]:
        for v in XW.VARS:
            pu, px = UW.walk(Ds, XW.VARS[v]["src"]), XW.walk(Ds, v)
            same = all((ru["p"][:7].tobytes() == rx["p"][:7].tobytes() and ru["sha"] == rx["sha"] and ru["nT"] == rx["nT"]) if ru["active"] else not rx["active"]
                       for (_, _, ru), (_, _, rx) in zip(pu, px))
            print("src [%s]: %s — b̂, T, X_T, X_R = wu_walk %s побитно: %s" % (name, XW.VARS[v]["id"], XW.VARS[v]["src"], same))
            bad += [] if same else ["[%s] %s: b̂ ≠ W8-U %s" % (name, v, XW.VARS[v]["src"])]
    return bad


def k_reg() -> list:
    p = OUTD / "REG.json"
    try:
        r = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return ["REG.json не читается: %s" % e]
    rows = r.get("rows", [])
    got = [(x.get("id"), x.get("role", "main")) for x in rows]
    want = [(XW.VARS[k]["id"], ROLES[XW.VARS[k]["id"]]) for k in XW.VARS]
    miss = [x for x in rows if not all(isinstance(x.get(f), str) and x.get(f) for f in ("id", "name", "formula", "params", "status"))]
    card = r.get("card_sha256") == _sha(OUTD / "CARD.md")
    try:
        RW2.rows_roles(r, _sha(p), "X")       # тот же разбор строк, что у регистратора волн ≥ W4 (только чтение)
        parse = ""
    except SystemExit as e:
        parse = str(e)
    ok = r.get("team") == "X" and got == want and not miss and card and not parse
    print("reg: команда %s, строк %d; (id, роль) = %s; поля заполнены: %s; card_sha256 = sha CARD.md: %s; разбор регистратора волн: %s" % (r.get("team"), len(rows), got, not miss, card, parse or "ok"))
    return [] if ok else ["REG.json: роли %s ≠ %s, пустые поля, card_sha256 ≠ CARD.md или отказ разбора (%s)" % (got, want, parse)]


def k_nest() -> list:
    D, bad, n = _D(), [], len(_D()["d"])
    empty = lambda a: np.array([], int)  # noqa: E731
    for v in XW.VARS:
        df = _run(D, v, pool=empty, src=UW.walk(D, XW.VARS[v]["src"], empty))
        same = np.array_equal(df["d"].to_numpy("datetime64[ns]"), D["d"]) and df["F"].to_numpy().tobytes() == D["F0"].tobytes()
        bad += [] if same else ["%s: пустой пул — F ≠ F_A побитно" % v]
    print("nest: пустой пул (реальные входы, rv = NaN, без подгонки) → F = F_A побитно у %d рядов: %s" % (len(XW.VARS), not bad))
    _, Dn = _worlds(D)[0]
    for v in XW.VARS:
        srcp, okc = UW.walk(Dn, XW.VARS[v]["src"]), True
        for c in (0.0, 0.37, -1.2):
            sc = [(a, b, dict(r, p=np.r_[c, np.zeros(6), np.full(XW.NP - 7, np.nan)]) if r["active"] else r) for a, b, r in srcp]
            ok = _run(Dn, v, src=sc)["F"].to_numpy().tobytes() == Dn["F0"].tobytes()
            okc &= ok
            bad += [] if ok else ["%s: h ≡ %.2f — F ≠ F_A побитно" % (v, c)]
        print("nest [%s]: %s — h ≡ константа (наклоны 0, свободный член 0; 0,37; −1,2) → F = F_A побитно: %s" % (_worlds(D)[0][0], XW.VARS[v]["id"], okc))
    for name, Ds in _worlds(D):
        rows = []
        DR = dict(Ds, F0=Ds["FR"])
        for v in XW.VARS:
            srcp = UW.walk(Ds, XW.VARS[v]["src"])
            px = XW.walk(Ds, v, src=srcp)
            cb = XW.const_bad(px, XW._lnA(srcp, n), Ds["masks"][XW.VARS[v]["z"]])
            rows.append("%s: ln A − ln A_U постоянна в месяце и = −(k_T + m_T): %s" % (XW.VARS[v]["id"], not cb))
            bad += ["[%s] %s %s" % (name, v, b) for b in cb[:3]]
        s2 = XW._lnA(SW.walk(Ds, "ws2n"), n).tobytes() == XW._lnA(XW.walk(Ds, "wx1n"), n).tobytes()     # ws_walk ws2n с F⁰ := F_A — оператор S над той же формой
        rows.append("W9-U1n = ws_walk ws2n (F⁰ := F_A) побитно: %s" % s2)
        bad += [] if s2 else ["[%s] W9-U1n ≠ ws2n над F_A" % name]
        if name.startswith("нуль"):
            Dr = KS.with_rv(DR, DR["F0"] * (Ds["rv"] / Ds["F0"]))       # тот же ε над S-RCK
            cu = _cost(Ds, _run(Ds, "wx1n"))[0]
            cs = _cost(Dr, SW.assemble(Dr, "ws2n", SW.walk(Dr, "ws2n")))[0]
            rows.append("цена W9-U1n к F_A %.6f %% = цена W8-S2n к S-RCK %.6f %% при том же ε (|Δ| %.1e)" % (cu, cs, abs(cu - cs)))
            bad += [] if abs(cu - cs) <= TOL_DIFF else ["нуль: цена U1n ≠ цене S2n при том же ε (%.2e)" % abs(cu - cs)]
        print("nest [%s]: %s" % (name, "; ".join(rows)))
    _, Dq = _worlds(D)[1]
    s2, u1n = SW.walk(dict(Dq, F0=Dq["FR"]), "ws2n"), XW.walk(Dq, "wx1n")       # тот же RV-мир, опора S-RCK: путь W8-S2n
    a0 = next(i for i, (_, _, r) in enumerate(u1n) if r["active"])
    first = u1n[a0][2]["lnA"].tobytes() == s2[a0][2]["lnA"].tobytes()
    later = float(np.max(np.abs(u1n[a0 + 12][2]["lnA"] - s2[a0 + 12][2]["lnA"])))
    print("nest [%s]: месяц %s (пул — только даты F_A = S-RCK, δ = 0 на T): ln A W9-U1n = ln A W8-S2n побитно: %s; через 12 месяцев max |Δ| = %.3e (> 0: опора и ошибки A действуют)"
          % (_worlds(D)[1][0], pd.Timestamp(Dq["d"][u1n[a0][0]]).date(), first, later))
    bad += [] if first and later > 0 else ["первый месяц U1n ≠ S2n или позже совпадает"]
    _, Db = _worlds(D)[2]
    d1 = float(np.max(np.abs(_run(Db, "wx1n")["lnA"].to_numpy() - _run(Db, "wu1")["lnA"].to_numpy())))
    d2 = float(np.max(np.abs(_run(Db, "wx1n")["lnA"].to_numpy())))
    print("nest: нетавтологичность — мир смещения: max |ln A(U1n) − ln A(U1)| = %.4f (> %.0e); max |ln A(U1n)| = %.4f (> %.0e)" % (d1, TOL_DIFF, d2, TOL_DIFF))
    return bad + ([] if d1 > TOL_DIFF and d2 > TOL_DIFF else ["U1n ≈ U1 или ≈ F_A на мире смещения — нормировка или форма слепа"])


def k_level() -> list:
    """Свойство mean_T A = 1 на конечной функции после обрезки — каждый активный месяц, 2 ряда, 3 мира; мутанты (а) clip(h − mean_T h) и «k_T применён» обязаны его нарушать."""
    D, bad = _D(), []
    for name, Ds in _worlds(D):
        for v in XW.VARS:
            parts = XW.walk(Ds, v)
            b = SW._prop_bad(Ds, parts)
            bad += ["[%s] %s %s" % (name, v, x) for x in b]
            print("level [%s] %s" % (name, SW._summary(XW.VARS[v]["id"], SW.levels(Ds, parts))))
    _, Dr = _worlds(D)[1]
    worst, mut_a, mut_k = 0.0, [], []
    for a, b, r in XW.walk(Dr, "wx1n"):
        if not r["active"]:
            continue
        P = np.asarray(RL.pool_of("CK", None, Dr["x"], a), int)
        T, _, _, _, hT, _ = XW._month(Dr, XW.VARS["wx1n"], a, b, P, r["p"][:7])
        la = np.clip(hT - hT.mean(), (hT - hT.mean()).min(), (hT - hT.mean()).max())
        mut_a.append(abs(float(np.mean(np.exp(la))) - 1.0))
        mut_k.append(abs(float(np.mean(np.exp(r["kU"] + hT))) - 1.0))       # уровень U1: k_T + clip(h) на T
        worst = max(worst, abs(float(np.mean(np.exp(SM.final(hT, hT)[0]))) - 1.0))
    print("level: мутант (а) clip(h − mean_T h) — max |mean_T A − 1| = %.2e; мутант «k_T применён» (уровень U1) — %.2e (оба обязаны > %.0e); конечная функция W9 на том же T — %.1e"
          % (max(mut_a), max(mut_k), TOL_MUT, worst))
    return bad + ([] if max(mut_a) > TOL_MUT and max(mut_k) > TOL_MUT and worst <= TOL_PROP else ["проверка свойства слепа к мутанту (а) или «k_T применён»"])


def k_q2dup() -> list:
    """Лемма для U1: наклоны гребня со свободным незаштрафованным членом не зависят от уровня цели ε_A; нормировка сокращает свободный член → «переобучение U1 под ограничением» = W9-U1n."""
    D = _D()
    _, Dr = _worlds(D)[1]
    lam, e = QM.lam_vec(QM.LAM_L, QM.LAM_Q, 7), np.log(Dr["rv"] / Dr["F0"])
    ds, dl, nm, skip = 0.0, 0.0, 0, []
    for a, b, r in XW.walk(Dr, "wx1n"):
        if not r["active"]:
            continue
        P = np.asarray(RL.pool_of("CK", None, Dr["x"], a), int)
        T, okR, XT, XR, _, _ = XW._month(Dr, XW.VARS["wx1n"], a, b, P, r["p"][:7])
        if not okR.any():
            skip.append(str(pd.Timestamp(Dr["d"][a]).date()))
            continue
        nm += 1
        QT, QR = W.design(XT, XR, "scale")
        b0 = QM.fit_ln(QT, e[T], lam)
        if b0.tobytes() != r["p"][:7].tobytes():
            return ["q2dup: b̂ гребня по ε_A ≠ b̂ прохода (%s)" % pd.Timestamp(Dr["d"][a]).date()]
        for c in (-0.3, 0.7):
            bc = QM.fit_ln(QT, e[T] + c, lam)
            ds = max(ds, float(np.max(np.abs(bc[1:] - b0[1:]))))
            dl = max(dl, float(np.max(np.abs(SM.final(QT @ bc, QR @ bc)[0] - SM.final(QT @ b0, QR @ b0)[0]))))
    print("q2dup: месяцев %d (целиком в маске, пропущены: %s); сдвиг цели ε_A → ε_A + c (c = −0,3; 0,7): max |Δ наклонов| = %.1e, max |Δ ln A после нормировки| = %.1e (допуск 1e-10) — "
          "уровень цели в задаче оценки U1 не определяет наклоны; переобученной строки нет (точный дубль)" % (nm, skip or "нет", ds, dl))
    return [] if ds <= 1e-10 and dl <= 1e-10 else ["U1: наклоны или ln A зависят от уровня цели (%.1e, %.1e)" % (ds, dl)]


def k_pit() -> list:
    D, bad = _D(), []
    Ds = KS.with_rv(D, SS.redist(D, PRE_PIT))
    base = {v: _run(Ds, v)["F"].to_numpy() for v in XW.VARS}
    rng = np.random.default_rng(PRE_PIT)
    pos = YA.month_starts(D["x"]["d"])
    act = [a for a in pos if len(RL.pool_of("CK", None, D["x"], a)) >= RW.MIN_POOL]
    for i in (act[10] + 5, act[40] + 3, act[70] + 9):
        ds = D["d"][i]
        C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), FR=Ds["FR"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
        fut_t, fut_d = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][fut_t] *= np.exp(rng.normal(0, 1.5, fut_t.sum()))
        C["F0"][fut_d] *= np.exp(rng.normal(0, 1.0, fut_d.sum()))
        C["FR"][fut_d] *= np.exp(rng.normal(0, 1.0, fut_d.sum()))
        for z in C["Z"].values():
            z[fut_d] += rng.normal(0, 2.0, z[fut_d].shape)
        ok = True
        for v in XW.VARS:
            if _run(C, v)["F"].to_numpy()[: i + 1].tobytes() != base[v][: i + 1].tobytes():
                ok = False
                bad.append("%s: порча после %s меняет прогноз ≤ d*" % (v, pd.Timestamp(ds).date()))
        a = max(p for p in pos if p <= i)
        P = RL.pool_of("CK", None, D["x"], a)
        j = int(P[np.argmax(D["tp"][P])])
        seen = {}
        for what, key in (("RV", "rv"), ("F_A", "F0"), ("S-RCK", "FR")):
            C2 = dict(Ds, **{key: Ds[key].copy()})
            C2[key][j] *= 50.0
            seen[what] = _run(C2, "wx1n")["F"].to_numpy()[a: i + 1].tobytes() != base["wx1n"][a: i + 1].tobytes()
        C3 = dict(Ds, rv=Ds["rv"].copy())
        C3["rv"][P] *= np.exp(rng.normal(0, 1.0, len(P)))
        fixed = _run(C3, "wx1n", src=UW.walk(Ds, "wu1"))["F"].to_numpy().tobytes() == base["wx1n"].tobytes()       # b̂ закреплены — уровень m_T и обрезка только по x
        print("pit: d* = %s — 2 ряда ≤ d* побитно при порче будущих RV, F_A, S-RCK, z: %s; пара пула t⁺ = %s: порча RV меняет U1n %s, F_A %s, S-RCK %s (ожидается False); "
              "при закреплённых b̂ порча RV всего пула не меняет U1n: %s" % (pd.Timestamp(ds).date(), ok, pd.Timestamp(D["tp"][j]).date(), seen["RV"], seen["F_A"], seen["S-RCK"], fixed))
        bad += [] if seen["RV"] and seen["F_A"] else ["проверка PIT слепа (порча пары пула не меняет U1n) при d* = %s" % pd.Timestamp(ds).date()]
        bad += [] if not seen["S-RCK"] else ["U1n зависит от S-RCK пары пула (d* = %s)" % pd.Timestamp(ds).date()]
        bad += [] if fixed else ["при закреплённых b̂ U1n зависит от RV пула — уровень не только по x (d* = %s)" % pd.Timestamp(ds).date()]
    mut = lambda a: np.append(RL.pool_of("CK", None, D["x"], a), a) if a < len(D["d"]) else RL.pool_of("CK", None, D["x"], a)  # noqa: E731  «закрыто + 1»: пара дня D
    for v in XW.VARS:
        for how, kw in (("в проходе U и W9", dict(pool=mut)), ("только в проходе W9 (b̂ честные)", dict(pool=mut, src=UW.walk(Ds, XW.VARS[v]["src"])))):
            try:
                _run(Ds, v, **kw)
                bad.append("%s: мутант «закрыто + 1» %s не отказан" % (v, how))
            except SystemExit:
                print("pit: %s — мутант пула «закрыто + 1» %s отказан сторожем: True" % (XW.VARS[v]["id"], how))
    return bad


def k_shift() -> list:
    D, bad = _D(), []
    src, pos, sdt = D["src"], D["pos"], D["sdates"]
    exact = bool((src == pos - WK.SHIFT).all() and (src >= 0).all() and (src < pos).all())
    lag = np.searchsorted(sdt, D["d"]) - src
    df = _run(KS.with_rv(D, KS.null(D, PRE_NULL)), "wx1ne")
    same_mask = bool((df["masked"].to_numpy() == D["masks"]["shift"]).all())
    v, n = XW.spec("wx1ne"), XW.spec("wx1n")
    rest = v["z"] == WK.VARS["wk1e"]["z"] == UW.VARS["wu1e"]["z"] and v["src"] == "wu1e" and n["src"] == "wu1"
    print("shift: источник x W9-U1ne = позиция − 252 сессии склада, без переноса: %s; лаг min/max %d/%d; маска = K1e (%d строк): %s; b̂ = W8-U1e, нормировка = W9-U1n, z = K1e: %s"
          % (exact, lag.min(), lag.max(), int(D["masks"]["shift"].sum()), same_mask, rest))
    bad += [] if exact and lag.min() == lag.max() == WK.SHIFT else ["сдвиг не ровно 252 сессии или с переносом"]
    return bad + ([] if same_mask and rest else ["маска, вход или источник b̂ W9-U1ne ≠ K1e / W8-U1e"])


def connected() -> bool:
    return "W9" in GU.WAVE_TEAMS and "X" in GU.WAVE_TEAMS["W9"]


def k_scan() -> list:
    if connected():
        b = GU.team_scan("X")
        print("scan: w1_guard.team_scan(X): %s" % (b or "пусто"))
        return b
    tab = GU.WAVE_TEAMS
    GU.WAVE_TEAMS = dict(tab, W9="X")       # только в этом процессе, до восстановления ниже; файл таблицы волн не меняется
    try:
        b = GU.team_scan("X")
    finally:
        GU.WAVE_TEAMS = tab
    print("scan: W9 не подключена в таблице волн (раздел I пакета, инженер) — скан под временной строкой \"W9\": \"X\" в процессе: %s; `--admit` требует подключения" % (b or "пусто"))
    return b


def _cost(Ds: dict, df: pd.DataFrame) -> tuple:
    a, F = _act(df), df["F"].to_numpy()
    fin = bool(np.isfinite(F).all() and (F > 0).all())
    return 100.0 * (KS.qlike(Ds["rv"][a], F[a]) / KS.qlike(Ds["rv"][a], Ds["F0"][a]) - 1.0), fin, a


def _null(cfg: dict, res: dict) -> list:
    D, bad, cost = _D(), [], {v: [] for v in ("wx1n", "wu1")}
    for sd in cfg["null"]:
        Ds = KS.with_rv(D, KS.null(D, sd))
        for v in cost:
            c, fin, _ = _cost(Ds, _run(Ds, v))
            cost[v].append(c)
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (нуль, seed %d)" % (v, sd)]
    for v, c in cost.items():
        c = np.array(c)
        nb = min(N_B8, len(c))
        g = c[: len(c) // nb * nb].reshape(-1, nb).mean(1)
        r = dict(b8=float(c[:nb].mean()), b8_seeds=list(cfg["null"][:nb]), mean_all=float(c.mean()), n_all=len(c), sd=float(c.std(ddof=1)), sd5=float(c.std(ddof=1) / np.sqrt(nb)),
                 groups_over=int((g > B8_MAX).sum()), groups=len(g), group_min=float(g.min()), group_max=float(g.max()), per_seed=[round(float(x), 6) for x in c])
        res["null_" + v] = r
        tag = "A-B8/A-B8w" if v == "wx1n" else "справочно"
        print("%s %s: B8 (seeds %d…%d) = %.3f %% (≤ %.2f); среднее по %d = %.3f %%; sd %.3f, sd среднего 5 %.3f; разброс (не условие): групп по 5 с B8 > %.2f — %d из %d [min %.3f; max %.3f]"
              % (tag, v, cfg["null"][0], cfg["null"][nb - 1], r["b8"], B8_MAX, r["n_all"], r["mean_all"], r["sd"], r["sd5"], B8_MAX, r["groups_over"], r["groups"], r["group_min"], r["group_max"]))
        if v == "wx1n":
            bad += [] if r["b8"] <= B8_MAX else ["A-B8 W9-U1n: %.3f %% > %.2f %%" % (r["b8"], B8_MAX)]
            bad += [] if r["mean_all"] <= B8_MAX else ["A-B8w W9-U1n: %.3f %% > %.2f %%" % (r["mean_all"], B8_MAX)]
    return bad


def _world(cfg: dict, wn: str, gen, delta: float, res: dict) -> list:
    D, bad = _D(), []
    lo = np.log(SS.oracle(D, delta) / D["F0"])
    vs = ("wx1n", "wu1")
    q, sh, sdr, lev = ({v: [] for v in vs} for _ in range(4))
    q0, qo = [], []
    for sd in cfg[wn]:
        Ds = KS.with_rv(D, gen(D, sd))
        for v in vs:
            df = _run(Ds, v)
            _, fin, a = _cost(Ds, df)
            la, o = df["lnA"].to_numpy()[a], lo[a]
            q[v].append(KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a]))
            sh[v].append(1.0 - float(np.var(la - o)) / float(np.var(o)))
            sdr[v].append(float(np.std(la)) / float(np.std(o)))
            lev[v].append(float(np.mean(la - o)))
            bad += [] if fin else ["%s: F не конечен или ≤ 0 (%s, seed %d)" % (v, wn, sd)]
        q0.append(KS.qlike(Ds["rv"][a], Ds["F0"][a]))
        qo.append(KS.qlike(Ds["rv"][a], SS.oracle(D, delta)[a]))
    m0, mo = float(np.mean(q0)), float(np.mean(qo))
    for v in vs:
        mv = float(np.mean(q[v]))
        r = dict(seeds=[cfg[wn][0], cfg[wn][-1]], q_FA=m0, q_orc=mo, q=mv, share_oracle=(m0 - mv) / (m0 - mo), r2_shape=float(np.mean(sh[v])), r2_shape_min=float(np.min(sh[v])),
                 sd_ratio_mean=float(np.mean(sdr[v])), sd_ratio_min=float(np.min(sdr[v])), level_err=float(np.mean(lev[v])), vs_FA_pct=100 * (mv / m0 - 1))
        res["%s_%s" % (wn, v)] = r
        cond = wn == "red" and v == "wx1n"
        print("%s [%s] %s: доля оракула %.3f; R²_shape %.3f (min %.3f); sd(ln A)/sd(ln A*) %.3f (min %.3f); ошибка уровня mean(ln A − ln A*) %+.4f; к F_A %.2f %%"
              % ("A-NZ/A-SH" if cond else "справочно", wn, v, r["share_oracle"], r["r2_shape"], r["r2_shape_min"], r["sd_ratio_mean"], r["sd_ratio_min"], r["level_err"], r["vs_FA_pct"]))
        if cond:
            bad += [] if r["share_oracle"] >= NZ_MIN and mv < m0 else ["A-NZ W9-U1n: доля %.3f < %.2f или не лучше F_A" % (r["share_oracle"], NZ_MIN)]
            bad += [] if r["r2_shape"] >= SH_MIN and r["sd_ratio_min"] >= SD_MIN else ["A-SH W9-U1n: R²_shape %.3f < %.2f или min sd-доля %.3f < %.2f" % (r["r2_shape"], SH_MIN, r["sd_ratio_min"], SD_MIN)]
    return bad


def syn(cfg: dict) -> tuple:
    """-> (bad, res): условия A-B8, A-B8w, A-NZ, A-SH, A-F и справочный мир смещения A."""
    res = {}
    bad = _null(cfg, res) + _world(cfg, "red", SS.redist, 0.0, res) + _world(cfg, "bias", SS.bias, SS.DELTA, res)
    return bad, res


CHECKS = dict(inputs=k_inputs, act=UC.k_act, src=k_src, reg=k_reg, nest=k_nest, level=k_level, q2dup=k_q2dup, pit=k_pit, shift=k_shift, scan=k_scan)


def _pre() -> dict:
    out = {}
    for k, f in CHECKS.items():
        b = f()
        out[k] = b
        print("%s: %s" % (k, "ok" if not b else "FAIL " + "; ".join(b)), flush=True)
    return out


def _shas() -> dict:
    return {"files": {f: _sha(WKD.ROOT / f) for f in FILES_FIX}, "closure": closure()}


def admit(cfg: dict, out: Path, lock: Path, pre=None) -> int:
    """Единственный допуск: отказ до расчёта при замке, результате или без подключения W9; замок — до первого расчёта, не снимается; результат — `out`. `pre` — подмена набора проверок
    (только для `--lock-test`)."""
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    if pre is None and not connected():
        raise SystemExit("W9 не подключена в таблице волн (раздел I) — допуск отказан до расчёта, замок не пишется")
    lock.write_text(json.dumps({"v": "wx-lock-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "sha256": _shas()},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта" % lock.name)
    before = snapshot(out.parent, (out.name, lock.name))
    bad = (pre or _pre)()
    print("ДОПУСК: seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in cfg.items()})
    b, res = syn(cfg)
    bad["syn"] = b
    ro = snapshot(out.parent, (out.name, lock.name)) == before
    ok = ro and not any(bad.values())
    print("только чтение (sha реестра, rck, склада и рядов K, W6-Q, W1-A, W8-U, W8-S, документов W8/U, W8/S и W9/X кроме ADMIT.*; выходов W9/X нет) до и после равны: %s" % ro)
    rec = {"v": "wx-admit-1", "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "admitted": ok, "fail": {k: x for k, x in bad.items() if x}, "read_only": ro,
           "sha256": _shas(), "seeds": {k: [v[0], v[-1]] for k, v in cfg.items()}, "result": res}
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("записан %s" % out.name)
    print("admit: %s" % ("ok" if ok else "FAIL " + ", ".join(k for k, x in bad.items() if x)))
    return 0 if ok else 1


def lock_test() -> list:
    """Замок и единственность на временных путях scratchpad (seeds разработки `CFG["lock"]`); проверки `--pre` заменены пустым набором (их проверяет `--pre`)."""
    d = SCR / "lock"
    d.mkdir(parents=True, exist_ok=True)
    out, lock, bad = d / "ADMIT.json", d / "ADMIT.lock", []
    for p in (out, lock):
        if p.exists():
            p.unlink()
    order = []
    rc = admit(CFG["lock"], out, lock, pre=lambda: order.append(lock.exists()) or {})
    rec = json.loads(out.read_text(encoding="utf-8"))
    lk = json.loads(lock.read_text(encoding="utf-8"))
    bad += [] if order == [True] else ["замок не существовал к началу расчёта"]
    bad += [] if lk["v"] == "wx-lock-1" and lk["seeds"]["null"] == [69460, 69464] and "closure" in lk["sha256"] else ["содержимое замка"]
    bad += [] if rec["v"] == "wx-admit-1" and "null_wx1n" in rec["result"] and lock.stat().st_mtime <= out.stat().st_mtime else ["содержимое результата или порядок записи"]
    for what in ("замок и результат", "только замок"):
        if what == "только замок":
            out.unlink()
        t0, b0 = time.time(), out.exists()
        try:
            admit(CFG["lock"], out, lock, pre=lambda: bad.append("расчёт начат при существующем %s" % what) or {})
            bad.append("повтор при существующем %s не отказан" % what)
        except SystemExit as e:
            print("lock-test: повтор при существующем %s отказан до расчёта (%.2f с): %s" % (what, time.time() - t0, e))
        bad += [] if out.exists() == b0 else ["повтор изменил наличие результата (%s)" % what]
    for p in (out, lock):
        if p.exists():
            p.unlink()
    lock2, out2 = d / "ADMIT2.lock", d / "ADMIT2.json"

    def boom():
        raise RuntimeError("исключение в середине допуска (подложено)")
    try:
        admit(CFG["lock"], out2, lock2, pre=boom)
    except RuntimeError:
        pass
    bad += [] if lock2.exists() and not out2.exists() else ["исключение в середине: замок снят или записан результат"]
    try:
        admit(CFG["lock"], out2, lock2, pre=lambda: bad.append("расчёт после исключения") or {})
        bad.append("повтор после исключения не отказан")
    except SystemExit:
        print("lock-test: после исключения в середине замок остался, результата нет, повтор отказан: True")
    lock2.unlink()
    lock3, out3 = d / "ADMIT3.lock", d / "ADMIT3.json"
    if not connected():
        try:
            admit(CFG["lock"], out3, lock3)
            bad.append("допуск без подключения W9 не отказан")
        except SystemExit as e:
            print("lock-test: без подключения W9 допуск отказан до расчёта, замок не записан (%s): %s" % (not lock3.exists(), e))
        bad += [] if not lock3.exists() and not out3.exists() else ["без подключения W9 записан замок или результат"]
    print("lock-test: первый допуск rc %d; замок до расчёта %s; боевые %s, %s существуют: %s" % (rc, order == [True], ADMIT.name, LOCK.name, ADMIT.exists() or LOCK.exists()))
    return bad + (["боевой ADMIT.* существует"] if ADMIT.exists() or LOCK.exists() else [])


def main(argv) -> int:
    mode = next((m for m in ("pre", "smoke", "lock-test", "admit") if "--" + m in argv), None)
    if mode is None:
        print(__doc__)
        return 2
    if mode == "admit":
        return admit(CFG["admit"], ADMIT, LOCK)
    before = snapshot()
    if mode == "pre":
        bad = _pre()
    elif mode == "smoke":
        print("ПРОВЕРКА ИСПОЛНИМОСТИ (seeds разработки, не допуск): seeds %s" % {k: "%d…%d" % (v[0], v[-1]) for k, v in CFG[mode].items()})
        bad = {"syn": syn(CFG[mode])[0]}
    else:
        bad = {"lock": lock_test()}
    ro = snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (sha реестра, rck, склада и рядов K, W6-Q, W1-A, W8-U, W8-S, документов W8/U, W8/S и W9/X кроме ADMIT.*; выходов W9/X нет) до и после равны: %s" % ro)
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
