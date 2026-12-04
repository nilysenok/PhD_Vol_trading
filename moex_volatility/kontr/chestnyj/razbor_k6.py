"""K6: разбор провала честного варианта (R1–R5). Из корня копии:

python3 -m moex_volatility.kontr.chestnyj.razbor_k6 --kub moex_volatility/kontr/out/kub/<метка> \
    --out docs/plany/kontr/chestnyj/razbor --anchors moex_volatility/kontr/out/k6_yakor [--processy 6]
Пишет R1_kak_schitalsya.md, R2_proshloe_protiv_goda.csv, R3_setka.csv, R3_razlozhenie.csv, R4_rezerv.csv, R5_ispolnenie.csv, R0_sverka.txt.
Выводы — вручную в RAZBOR.md (по этим файлам).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .. import sverka
from . import portfel_e, razbor_otbor as ro, razbor_proshloe, razbor_r1, razbor_setka
from .kub_chtenie import Kub

CELI = {k: v[0] * (-1 if k[1] == "prosadka_pct" else 1) for k, v in sverka.NAPECHATANO.items()}


def _planka(m):
    return next((f"±{p} %" for p in (5, 10, 20) if m <= p), "нет")


def dobavit_celi(df):
    df = df.copy()
    cel = [CELI.get((r.strategiya, r.pokazatel), 0.67 if r.pokazatel == "korrelyaciya" else np.nan) for r in df.itertuples()]
    df["cel"] = cel
    df["otklonenie_pct"] = (df["znachenie"] - df["cel"]) / df["cel"].abs() * 100
    mera = df.groupby(["variant", "ispolnenie"])["otklonenie_pct"].apply(
        lambda s: s[[i for i in s.index if df.loc[i, "pokazatel"] != "korrelyaciya"]].abs().max())
    df["mera_varianta_pct"] = [mera[(r.variant, r.ispolnenie)] for r in df.itertuples()]
    df["planka"] = [_planka(m) for m in df["mera_varianta_pct"]]
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--anchors", default="moex_volatility/kontr/out/k6_yakor")
    ap.add_argument("--processy", type=int, default=6)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    kub = Kub(a.kub)
    per = portfel_e.Period(kub)
    log = []
    kls = {(v, e): ro.klejka_vse(a.kub, v, e, a.processy) for v in ("pech", "chest") for e in range(3)}
    print(f"отбор по кубу готов за {time.time() - t0:.0f} с", flush=True)
    for v in ("pech", "chest"):
        r = ro.sravnit_s_a2(kls[(v, 0)], Path(a.anchors) / "A2_PARAMETRY.csv", v)
        log.append(f"отбор по кубу = A2_PARAMETRY, {ro.IMYA[v]}: клеток {r['kletok']}; порядок топ-10 равен {r['poryadok_top10']}; "
                   f"множество топ-10 равно {r['mnozhestvo_top10']}; флаг резерва равен {r['rezerv']}")
    res3 = razbor_setka.schitat(a.kub, a.processy)
    razbor_setka.tablica(res3).to_csv(out / "R3_setka.csv", index=False)
    kl0 = {"pech": kls[("pech", 0)], "chest": kls[("chest", 0)]}
    razbor_otbor_df = ro.razlozhenie(kub, per, res3, kl0)
    razbor_otbor_df.to_csv(out / "R3_razlozhenie.csv", index=False)
    ro.r4(kub, per, kl0).to_csv(out / "R4_rezerv.csv", index=False)
    dobavit_celi(ro.r5(kub, per, kls)).to_csv(out / "R5_ispolnenie.csv", index=False)
    razbor_proshloe.tablica(a.kub).to_csv(out / "R2_proshloe_protiv_goda.csv", index=False)
    rez = "\n".join(f"- {ro.IMYA[v]}: клеток с резервом {sum(x['rezerv'] for x in kl0[v].values())} из {len(kl0[v])}" for v in kl0)
    (out / "R1_kak_schitalsya.md").write_text(razbor_r1.tekst(a.kub, rez))
    (out / "R0_sverka.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    print(f"готово за {time.time() - t0:.0f} с")
    return 0


if __name__ == "__main__":
    sys.exit(main())
