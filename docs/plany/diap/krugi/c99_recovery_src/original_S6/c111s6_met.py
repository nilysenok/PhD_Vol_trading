"""Ц111с S6: показатели (копия c110s6_met: ряд с делителем N, Шарп окна, годы с max(1 января, r0)), журнал просмотров."""
from __future__ import annotations
import sys, json, pickle
sys.path.insert(0, "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/bcbcbb6a-5908-40eb-b928-af0640c5550b/scratchpad/c111s_S6")
from c111s6_lib import np, pd, P, ST, MY, KONEC, GODY  # noqa: E402


def ryadN(d, st, okno, bum, N):
    kal, m, _ = P._okno(d, okno, sorted(bum))
    kr = st.reindex(kal).to_numpy(dtype="float64"); assert not np.isnan(kr).any()
    cal = np.ones(len(kal)); cal[1:] = np.diff(kal.to_numpy()).astype("timedelta64[D]").astype("float64")
    r = m["net"].sum(axis=1) / N; e = np.minimum(1.0, m["eksp"].sum(axis=1) / N); stav = kr / 365.0 * cal
    tot = r + (1.0 - e) * stav
    return pd.DataFrame({"r": r, "e": e, "total": tot, "excess": tot - stav}, index=kal)


def shN(d, st, a, b, bum, N):
    a, b = pd.Timestamp(a), pd.Timestamp(b); rp = ryadN(d, st, (a, b), bum, N); n = len(rp)
    Lg = ((b - a).days + 1) / P.GODOV_DNEJ
    return P._sharpe(rp["excess"].to_numpy(), rp["total"].to_numpy(), np.sqrt(n / Lg))


def sh_skleiki(kuski, a, b):
    """Шарп склеенного ряда (как c78): mean(excess)·√(n/L)/std(total), L = (b − a + 1)/365,25."""
    s = pd.concat(kuski).sort_index(); assert s.index.is_unique
    L = ((pd.Timestamp(b) - pd.Timestamp(a)).days + 1) / P.GODOV_DNEJ
    return P._sharpe(s["excess"].to_numpy(), s["total"].to_numpy(), np.sqrt(len(s) / L))


def metriki(d, sd, st, bum, N, r0, gody=GODY):
    bum = sorted(bum); ok = (r0, KONEC); rp = ryadN(d, st, ok, bum, N); Lg = ((KONEC - r0).days + 1) / P.GODOV_DNEJ
    m = {"sh": shN(d, st, r0, KONEC, bum, N), "doh": 100 * float(rp["r"].sum()) / Lg}
    pb = P.po_bumagam(d, ok, bum); m["pr"] = float(pb["prosadka_pct"].sum()) / N
    m["prib"] = float(pb.loc[pb["dnej_v_pozicii"] > 0, "dolya_pribylnyh_dnej_pct"].mean())
    s2 = max(r0, pd.Timestamp("2019-01-01")) if r0.year < 2019 else r0
    m["R1"], m["R2"] = shN(d, st, r0, "2018-12-31", bum, N), shN(d, st, s2, KONEC, bum, N)
    m["gody"] = {g: float(P.srez_goda(rp, max(pd.Timestamp(g, 1, 1), r0), pd.Timestamp(g, 12, 31))["sharpe_ew"]) for g in gody}
    m["gmin"] = min(m["gody"].values()); m["gmin_g"] = min(m["gody"], key=m["gody"].get)
    d5, k5 = ST.bez_luchshih_sdelok(d, sd, ok, 0.05); m["b5"] = shN(d5, st, r0, KONEC, bum, N); m["k5"] = k5
    s_ = ST.sdelki_v_okne(sd, ok); m["n_sd"] = len(s_)
    m["sdelka"] = (100 * float(s_["rezultat"].mean()), 100 * float(s_["rezultat"].std(ddof=1) / np.sqrt(len(s_))))
    m["rp"] = rp
    return m


def fmt(m):
    return ("Ш %.3f (r0-18 %.3f/19-21 %.3f) гмин %.3f (%d) дох %.2f Пр %.2f приб %.2f б5 %.3f сделка %.3f±%.3f%% (n %d) годы %s" % (
        m["sh"], m["R1"], m["R2"], m["gmin"], m["gmin_g"], m["doh"], m["pr"], m["prib"], m["b5"], *m["sdelka"], m["n_sd"],
        " ".join("%.2f" % m["gody"][g] for g in sorted(m["gody"]))))


def bez_rp(m):
    return {k: v for k, v in m.items() if k != "rp"}


def sohr(imya, obj):
    with open(MY + "/" + imya + ".pkl", "wb") as f:
        pickle.dump(obj, f, protocol=5)


def zagr(imya):
    with open(MY + "/" + imya + ".pkl", "rb") as f:
        return pickle.load(f)


def zapis(opis, vid, m=None):
    rec = {"opis": opis, "vid": vid}
    if m is not None:
        rec["opis"] += "; " + fmt(m); rec.update({k: m.get(k) for k in ("sh", "R1", "R2", "doh", "pr", "prib")})
    with open(MY + "/prosmotry.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
