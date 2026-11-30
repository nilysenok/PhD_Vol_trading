"""C12, А0 (dev, потолок): сборка кадров, сверки с отчётами C8–C10 и с М17 dev манифеста FIX R9; тождества каналов.

Сверки: М17 действующих F (HG 0,2634; F5c 0,3609; HS22 0,4958); HH½ = ½ B0c8 + ½ LIN (по построению), P5½ = ½ F0 + ½ L,
M22 = ½ X + ½ L, F5c = ⅔ P5½ + ⅓ HH½(d), HS22 = ⅔ M22 + ⅓ P5½(d); М17 версий R9 (среднее потерь зёрен) против `numbers.m17_dev`
манифеста (окно манифеста — все строки dev версии, здесь — строки ключа гибрида: допустимо расхождение в 4-м знаке).
"""
import json
import sys

import numpy as np

import c12_common as K

FIXN = {1: {"X1.S5S1": "T2S5.S1", "X1.S3S1": "T2S3.S1", "J1.K1E1": "T1S5.h1.Z.K1E1"},
        5: {"X5.K2": "T2S5.K2", "X5.D1": "T2S2.D1", "L5.S4S1": "T3S4.h5.S1", "J5.FINAL": "T1-FULL-FINAL", "J5.E2P6": "T1S7.h5.Z.E2P6"},
        22: {"X22.Kc": "T2S4.Kc", "J22.J1b": "T1c10.J1b", "J22.FINAL": "T1-FULL-FINAL"}}


def fixnum(h, sid):
    d = json.loads((K.ROOT / f"docs/otchety/gl3v/FIX/FIX_h{h}.json").read_text(encoding="utf-8"))
    return [v["numbers"]["m17_dev"] for v in d["versions"] if v["series_id"] == sid][0]


def main():
    for h in (1, 5, 22):
        key, s = K.frame(h)
        y = key["y"].to_numpy(float)
        print(f"\n## h = {h}: строк {len(key)}, даты ≤ {key['date'].max().date()}, t⁺ ≤ {key['tp'].max().date()}")
        for nm, v in s.items():
            print(f"  {nm}: М17 {K.m17(key, K.qlike(y, v)):.5f}")
        if h == 5:
            print("  |P5½ − (½F0 + ½L)| max", float(np.abs(s["P5½"] - 0.5 * (s["F0"] + s["L"])).max()))
            hh = K.other("T4C8H1.unit_h1_O.pkl", "HH½", key)
            print("  |F5c − (⅔P5½ + ⅓HH½(d))| max", float(np.abs(s["F"] - (2 / 3 * s["P5½"] + hh / 3)).max()))
        if h == 22:
            print("  |M22 − (½X + ½L)| max", float(np.abs(s["M22"] - 0.5 * (s["X"] + s["L"])).max()))
            p5 = K.other("T4C8H5.unit_h5_O.pkl", "P5½", key)
            print("  |HS22 − (⅔M22 + ⅓P5½(d))| max", float(np.abs(s["F"] - (2 / 3 * s["M22"] + p5 / 3)).max()))
        for nm, sid in FIXN[h].items():
            r = K.r9(nm, key)
            print(f"  R9 {nm} ({sid}): М17 канала (геом. зёрен) {K.m17(key, K.qlike(y, r['lf'])):.5f}; "
                  f"М17 среднее потерь зёрен {K.m17_seeds(key, y, r['seeds']):.5f}; FIX m17_dev {fixnum(h, sid):.5f}; зёрен {len(r['seeds'])}")
    print("OK a0")


if __name__ == "__main__":
    sys.exit(main())
