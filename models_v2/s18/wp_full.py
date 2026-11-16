"""W5-P, полная таблица сравнений и масштаб P1s (Ж-281 п. 2–3; толкование координатора 13:56). Только чтение рядов W1–W5: пишет только `docs/otchety/harj_struct/W5/P/FULL_TABLE.csv` и `P1S_SCALE.csv`.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение; P-ряды не кандидаты (B8 не пройден, Ж-280).
Одно определение статистик — функции оценщика без своих формул: `a_eval_tab.losses` (QLIKE дня), `a_eval_tab._row` (Δ % от базы, интервал 90 % стационарного бутстрапа B = 10 000 / блок 20 / seed 0, p бутстрапа, DM NW-8 односторонний),
`w1_eval_cfg.frame` (d, t_plus, rv = rck побитно), `w1_eval_cfg.real_controls` (K2 = XGBoost, K3 = LightGBM).
- FULL_TABLE: каждый из W5-P1, P2, P1s, P1e против W4-O1a (A/K 50/50), W1-A, S-RCK, S-RCD, K2, K3. Скорректированное p: строка семейства (`EVAL_STATS.csv`, kind = main) — p Холма N из `EVAL_STATS` («Холм N 1022»),
  при этом пересчитанные QLIKE, Δ, интервал, p DM и p бутстрапа сверяются со строкой семейства на точности файла (12 значащих цифр, иначе отказ); прочие — Бонферрони min(1, N·p_DM) («верхняя граница, справочно»). N — из ключа `S.W5.P.registered` (№ 178).
- P1S_SCALE: P1s против P1 — прогнозы (max/медиана |Δ ln F| на активных датах вне маски, число дат |Δ| > 1e-6, corr ln F), качество (`_row`), нулевой мир B8 (seeds карточки 10…14, синтетика `wk_syn.null`),
  квадратичные коэффициенты: P1 — p4…p6 сохранённого ряда; P1s — p4…p6 / sd_T(z̃²) месяца (в единицах z̃²; sd_T — по входам склада K без целей).
Запуск: python3 -W ignore -m models_v2.s18.wp_full --write | --check (только чтение: пересчёт и сверка с файлами)"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import datetime  # noqa: E402
import hashlib  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import a_eval_tab as AT  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import w1_eval_cfg as C  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_model as M  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import wp_walk as W  # noqa: E402

ROOT = WKD.ROOT
H = ROOT / "data/regen/harj_struct"
DOCS = ROOT / "docs/otchety/harj_struct/W5/P"
OUT_FULL, OUT_SCALE, STATS = DOCS / "FULL_TABLE.csv", DOCS / "P1S_SCALE.csv", DOCS / "EVAL_STATS.csv"
SERIES = {"W5-P1": W.OUT / "W5-P1.parquet", "W5-P2": W.OUT / "W5-P2.parquet", "W5-P1s": W.OUT / "W5-P1s.parquet", "W5-P1e": W.OUT / "W5-P1e.parquet"}
BASES = {"W4-O1a": H / "W4/O/W4-O1a.parquet", "W1-A": H / "W1/A/W1-A1.parquet", "S-RCK": WFD.RCK, "S-RCD": H / "RD/rcd.parquet", "K2": None, "K3": None}
NAMES = {"W4-O1a": "A/K 50/50", "K2": "XGBoost", "K3": "LightGBM"}
CODE = ("models_v2/s18/wp_full.py", "models_v2/s18/a_eval_tab.py", "models_v2/s18/a_eval_stat.py", "models_v2/s18/w1_eval_cfg.py", "models_v2/s18/wp_walk.py")
KEY, NULL_SEEDS, TINY = "S.W5.P.registered", (10, 11, 12, 13, 14), 1e-6
COLS = ["series", "base", "base_name", "qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "p_boot", "p_adj", "adj", "family_hyp"]


def _sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def code_sha() -> str:
    h = hashlib.sha256()
    for p in CODE:
        h.update((ROOT / p).read_bytes())
    return h.hexdigest()


def n_key() -> int:
    k = C.read_cp(REG.CKPT).get(KEY)
    if not isinstance(k, dict) or not isinstance(k.get("n"), int):
        raise SystemExit("нет ключа %s с n — отказ" % KEY)
    return k["n"]


def load() -> tuple:
    rk = pd.read_parquet(WFD.RCK)
    tp = pd.DatetimeIndex(rk["t_plus"])
    if C.dates_sha(rk["d"], tp) != (C.T_SHA, C.P_SHA):
        raise SystemExit("sha дат ≠ пакету — отказ")
    F = {k: C.frame(k, p, rk)["F"].to_numpy(float) for k, p in SERIES.items()}
    F["S-RCK"] = rk["F"].to_numpy(float)
    for k in ("W4-O1a", "W1-A", "S-RCD"):
        F[k] = C.frame(k, BASES[k], rk)["F"].to_numpy(float)
    rc = C.real_controls(rk)
    F["K2"], F["K3"] = np.asarray(rc["K2"], float), np.asarray(rc["K3"], float)
    rv = rk["rv"].to_numpy(float)
    return rv, tp, F, AT.losses(rv, F)


def full(rv, tp, F, ls, N: int) -> pd.DataFrame:
    st = pd.read_csv(STATS, comment="#")
    fam = st[(st["kind"] == "main") & (st["window"] == "M")]
    allm, rows = np.ones(len(tp), bool), []
    for h in SERIES:
        for b in BASES:
            r = AT._row("full", "M", "", h, b, ls, tp, allm)
            f = fam[(fam["series"] == h) & (fam["base"] == b)]
            if len(f):
                f = f.iloc[0]
                bad = [k for k in ("qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "p_boot") if float("%.12g" % float(r[k])) != float(f[k])]       # EVAL_STATS хранит 12 значащих цифр — сверка на точности файла
                if bad:
                    raise SystemExit("%s против %s: пересчёт ≠ EVAL_STATS (%s) по %s — отказ" % (h, b, f["hypothesis"], bad))
                padj, adj, hyp = float(f["p_holm_N"]), "Холм N %d (строка семейства EVAL_STATS)" % int(f["n_holm"]), f["hypothesis"]
            else:
                padj, adj, hyp = min(1.0, N * float(r["p_dm"])), "Бонферрони min(1, %d·p) — верхняя граница, справочно" % N, ""
            rows.append(dict(series=h, base=b, base_name=NAMES.get(b, b), qlike_h=r["qlike_h"], qlike_b=r["qlike_b"], delta_pct=r["delta_pct"], lo90=r["lo90"], hi90=r["hi90"],
                             p_dm=r["p_dm"], p_boot=r["p_boot"], p_adj=padj, adj=adj, family_hyp=hyp))
    n_fam = sum(bool(r["family_hyp"]) for r in rows)
    if n_fam != len(fam[fam["series"].isin(list(SERIES)) & fam["base"].isin(list(BASES))]):
        raise SystemExit("не все строки семейства с базами таблицы сверены — отказ")
    return pd.DataFrame(rows, columns=COLS)


def _sd_q(D: dict) -> dict:
    """sd_T(z̃²) месяца по входам склада K (без целей): {позиция начала месяца: (3,)}."""
    x, mask, Z, out = D["x"], D["masks"]["main"], D["Z"]["main"], {}
    pos = YA.month_starts(x["d"])
    for a, b in zip(pos, pos[1:] + [len(x)]):
        P = RL.pool_of("CK", None, x, a)
        if len(P) >= RW.MIN_POOL:
            T = P[~mask[P]]
            XT, _ = M.std(Z[T], Z[T[:1]])
            sd = (XT[:, 1:] ** 2).std(axis=0, ddof=1)
            out[a] = np.where(sd > 0, sd, 1.0)
    return out


def scale(rv, tp, F, ls) -> pd.DataFrame:
    p1, p1s = pd.read_parquet(SERIES["W5-P1"]), pd.read_parquet(SERIES["W5-P1s"])
    act = (p1["active"] & ~p1["masked"]).to_numpy()
    d = np.abs(np.log(F["W5-P1s"] / F["W5-P1"]))[act]
    r = AT._row("full", "M", "", "W5-P1s", "W5-P1", ls, tp, np.ones(len(tp), bool))
    rows = [("прогнозы", "max_abs_dlnF", float(d.max()), "активные даты вне маски, n = %d" % act.sum()),
            ("прогнозы", "median_abs_dlnF", float(np.median(d)), ""),
            ("прогнозы", "n_dates_abs_dlnF_gt_1e-6", int((d > TINY).sum()), "из %d" % act.sum()),
            ("прогнозы", "corr_lnF", float(np.corrcoef(np.log(F["W5-P1s"][act]), np.log(F["W5-P1"][act]))[0, 1]), ""),
            ("прогнозы", "corr_lnA", float(np.corrcoef(p1s["lnA"].to_numpy()[act], p1["lnA"].to_numpy()[act])[0, 1]), "")]
    rows += [("качество", k, float(r[k]), "P1s против P1, 2198 дат") for k in ("qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "p_boot")]
    D = WK.load(st=WKD.load(WKD.OUT))
    for sd in NULL_SEEDS:
        Ds = KS.with_rv(D, KS.null(D, sd))
        for v in ("wp1", "wp1s"):
            df = W.assemble(Ds, v, W.walk(Ds, v))
            a = (df["active"] & ~df["masked"]).to_numpy()
            rows.append(("нуль B8 (синтетика)", "cost_%s_seed%d" % (W.VARS[v]["id"], sd), 100 * (KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a]) / KS.qlike(Ds["rv"][a], Ds["F0"][a]) - 1), "% к F⁰, активные даты"))
    sdq = _sd_q(D)
    ref = p1.groupby("refit").first()
    refs = p1s.groupby("refit").first()
    pos = {pd.Timestamp(D["d"][a]): a for a in sdq}
    g1, g1s, sds = [], [], []
    for t in ref.index[ref["active"].to_numpy(bool)]:
        sd_ = sdq[pos[pd.Timestamp(t)]]
        g1.append(ref.loc[t, ["p4", "p5", "p6"]].to_numpy(float))
        g1s.append(refs.loc[t, ["p4", "p5", "p6"]].to_numpy(float) / sd_)
        sds.append(sd_)
    g1, g1s, sds = np.array(g1), np.array(g1s), np.array(sds)
    for j, z in enumerate(("z1", "z2", "z3")):
        rows += [("параметры", "median_gamma_q_P1_%s" % z, float(np.median(g1[:, j])), "коэффициент z̃², %d месяцев" % len(g1)),
                 ("параметры", "median_gamma_q_P1s_%s_in_z2_units" % z, float(np.median(g1s[:, j])), "p/sd_T"),
                 ("параметры", "max_abs_diff_gamma_q_%s" % z, float(np.max(np.abs(g1s[:, j] - g1[:, j]))), "в единицах z̃²"),
                 ("параметры", "median_sd_T_zq_%s" % z, float(np.median(sds[:, j])), "")]
    return pd.DataFrame(rows, columns=["block", "key", "value", "note"])


def _header(kind: str) -> str:
    ins = {str(p.relative_to(ROOT)): _sha(p) for p in list(SERIES.values()) + [p for p in BASES.values() if p is not None] + [STATS]}
    return ("# wp-full-1 · %s · DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение; P-ряды не кандидаты (B8 не пройден, Ж-280)\n"
            "# записано %s по часам машины; код sha256 %s (%s)\n# входы sha256: %s; K2, K3 — `w1_eval_cfg.real_controls`\n"
            % (kind, datetime.datetime.now().isoformat(timespec="seconds"), code_sha(), ", ".join(CODE), "; ".join("%s=%s" % kv for kv in ins.items())))


def _body(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, float_format="%.12g")


def _file_body(p) -> str:
    return "".join(ln for ln in p.read_text(encoding="utf-8").splitlines(keepends=True) if not ln.startswith("#"))


def main(argv) -> int:
    if "--write" not in argv and "--check" not in argv:
        print(__doc__)
        return 2
    rv, tp, F, ls = load()
    ft, sc = full(rv, tp, F, ls, n_key()), scale(rv, tp, F, ls)
    print("full: строк %d, из них семейства (сверены с EVAL_STATS на точности файла, 12 значащих цифр; все 7 полей совпали) %d" % (len(ft), int((ft["family_hyp"] != "").sum())))
    if "--check" in argv:
        bad = [p.name for p, df in ((OUT_FULL, ft), (OUT_SCALE, sc)) if not p.exists() or _file_body(p) != _body(df)]
        print("check: %s" % ("ok — файлы совпадают с пересчётом" if not bad else "FAIL: " + ", ".join(bad)))
        return 1 if bad else 0
    for p, df, kind in ((OUT_FULL, ft, "полная таблица сравнений Ж-281 п. 2"), (OUT_SCALE, sc, "масштаб квадратов P1s против P1, Ж-281 п. 3")):
        _write(p, _header(kind) + _body(df))
    return 0


def _write(out, text: str) -> None:
    """Атомарная запись в `out` (только OUT_FULL / OUT_SCALE); существующий файл — отказ."""
    if out not in (OUT_FULL, OUT_SCALE):
        raise SystemExit("запись разрешена только в FULL_TABLE.csv и P1S_SCALE.csv")
    if out.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % out.name)
    out.with_name(out.stem + ".tmp.csv").write_text(text, encoding="utf-8")
    out.with_name(out.stem + ".tmp.csv").replace(out)
    print("записан %s" % out.name)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
