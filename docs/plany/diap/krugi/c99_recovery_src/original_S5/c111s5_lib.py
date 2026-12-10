"""Ц111с S5: импорт стендов c110s_S5 → c109s_S5 → c108s_S5 → c107s_S5 (только чтение; MY переназначен на c111s_S5) + свои функции:
описание 1401 с заменой полей, спред с окном выхода «три бара с бара выхода», средняя сделка до и после спреда, сводка показателей.
Пишет только в c111s_S5."""
from __future__ import annotations
import os, sys, json, pickle, copy
sys.dont_write_bytecode = True
SP = "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/bcbcbb6a-5908-40eb-b928-af0640c5550b/scratchpad"
MY = SP + "/c111s_S5"
os.environ["NUMBA_CACHE_DIR"] = MY + "/numba"
sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap/scripts/diap")
import numba  # noqa: E402,F401  — конфиг numba читается здесь (кэш — в c111s_S5)
sys.path.insert(0, SP + "/c110s_S5")
import c110s5_lib as M10  # noqa: E402
import c109s5_lib as M9  # noqa: E402
import c108s5_lib as M8  # noqa: E402
import c107s5_lib as L7  # noqa: E402
from c110s5_lib import (D, DV, ISP, P, DJ, ST, np, pd, GR, GR1, B17, GODY, SEED, syrye, rynok, den61, oborot, maska_vne, progon,  # noqa
                        masht, tri, shw, metriki, fmt, bez_tr, za_spredom, mesta, B47, DOPV, bez_sdelok, dni_iz, sezon)
from c108s5_lib import pok_akt  # noqa: E402
from c107s5_lib import ar_spred  # noqa: E402
M10.MY = MY; M9.MY = MY; M8.MY = MY; L7.MY = MY
os.environ["NUMBA_CACHE_DIR"] = MY + "/numba"
OP0 = L7.op1401


def s_opisaniem(**zamena):
    """progon() считает 1401 с заменой полей верхнего уровня (общих для всех участников); rost_pct — внутри propusk_indeks."""
    op = copy.deepcopy(OP0())
    for k, v in zamena.items():
        if k == "rost_pct":
            op["propusk_indeks"] = dict(op["propusk_indeks"], rost_pct=v)
        else:
            op[k] = v
    L7.op1401 = lambda: copy.deepcopy(op)
    return op


def vernut():
    L7.op1401 = OP0


def okno_vyhoda(vv):
    """Три бара с бара выхода: (hhmm, hhmm + 20 мин)."""
    h, m = map(int, vv.split(":")); a = h * 60 + m; b = a + 20
    return (h * 100 + m, (b // 60) * 100 + b % 60)


def spred_slovar(r, bumagi, S0, vv):
    """S для za_spredom: вход — S0 (18:00–18:40, кэш c108); выход — S0 при 10:30, иначе ar_spred по окну okno_vyhoda(vv)."""
    if vv == "10:30":
        return {k: v for k, v in S0.items() if k[0] in bumagi}
    ok = okno_vyhoda(vv); S = {}
    for t in bumagi:
        S[(t, "vh")] = S0[(t, "vh")]; S[(t, "vy")] = ar_spred(r["bary"][t], ok)
    return S


def sr_sdelka(sd, W, S=None):
    """Средняя сделка, % позиции участника (rezultat / ves), со ст. ошибкой; S — вычет (S_вх(год входа) + S_вых(год выхода))/2."""
    z = ST.sdelki_v_okne(sd, W); z = z[z["ves"] > 0]
    x = z["rezultat"].to_numpy(float) / z["ves"].to_numpy(float)
    if S is not None:
        gv = pd.to_datetime(z["vhod"]).dt.year.to_numpy(); vy = pd.to_datetime(z["vyhod"])
        gy = np.where(vy.isna(), np.nan, vy.dt.year.to_numpy(float))
        c = np.array([S[(t, "vh")][int(a)] / 2 + (S[(t, "vy")][int(b)] / 2 if np.isfinite(b) else 0.0)
                      for t, a, b in zip(z["ticker"], gv, gy)])
        x = x - c
    return 100 * float(x.mean()), 100 * float(x.std(ddof=1) / np.sqrt(len(x))), len(x)


def svodka(d, sd, st, bum, W, okR=None):
    """Шарп, годы, худший год, доходность, просадка, доля прибыльных дней (по бумагам с днями в позиции); Шарп 2018–2021 и на R."""
    m = metriki(d, sd, st, bum, W, korotko=True); bum = sorted(bum)
    m["prib_akt"] = pok_akt(d, st, W, bum)["dolya_pribylnyh_dnej_pct"]
    m["s1821x"] = shw(d, st, bum, "2018-01-01", "2021-12-31")
    if okR is not None:
        m["shR"] = shw(d, st, bum, *okR)
    return bez_tr(m)


def stroka(nm, m, sr):
    return "%-14s Ш %.3f (R %s) гмин %.3f (%d) ср.сделка %.3f ± %.3f (n %d) ПД %.2f Пр %.2f дох %.2f 18-21 %.3f годы %s" % (
        nm, m["sh"], "%.3f" % m["shR"] if "shR" in m else "—", m["gmin"], m["gmin_g"], sr[0], sr[1], sr[2], m["prib_akt"], m["pr"], m["doh"],
        m["s1821x"], " ".join("%.2f" % m["gody"][g] for g in GODY))


def zapis(opis, vid, m=None):
    rec = {"opis": opis, "vid": vid}
    if m is not None:
        rec.update({k: m.get(k) for k in ("sh", "R1", "R2", "doh", "pr", "prib_akt")})
    with open(MY + "/prosmotry.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")


def sohr(imya, obj):
    with open(MY + "/" + imya + ".pkl", "wb") as f:
        pickle.dump(obj, f, protocol=5)
