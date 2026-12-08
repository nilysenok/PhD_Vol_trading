"""Z04: расширенная панель гибрида. `python3 -m models_v2.gl3v.gibrid.rasshir --build` — пишет `data/regen/gl3v_gibrid/panel_r/PANEL_R_*`;
`--check` — пересборка дважды (sha256 равны), сверка М17 дополнительных рядов с числами источников, покрытие, проверка сдвига, подмена данных после d, отчёт RASSHIR.md.
Код возврата 0 — только если всё совпало, утечек нет и пересборка побайтно одинакова."""
from __future__ import annotations

import sys

import pandas as pd

from . import puti, rasshir_do2017 as D, rasshir_otchet as O, rasshir_proverka as V, rasshir_ryady as R, rasshir_sbor as B, rasshir_sostoyanie as S

OUT = puti.REPO / "docs/plany/gibrid/rasshir"


def sobrat() -> list:
    hist = S.istoriya()
    return B.zapisat(hist) + D.zapisat(hist)


def check() -> int:
    a, b = sobrat(), sobrat()
    det = a == b
    OUT.mkdir(parents=True, exist_ok=True)
    sv, bez, pk, sd, pm = V.sverka(), V.M17_bez_ozhidaniya(), V.pokrytie(), V.sdvig(), V.podmena()
    sv.to_csv(OUT / "SVERKA_M17_R.csv", index=False, float_format="%.9f")
    bez.to_csv(OUT / "M17_BEZ_CHISLA_R.csv", index=False, float_format="%.9f")
    pk.to_csv(OUT / "POKRYTIE_R.csv", index=False, float_format="%.6f")
    sd.to_csv(OUT / "SDVIG_R.csv", index=False, float_format="%.6f")
    pd.DataFrame(a, columns=["period", "h", "strok", "v_m17_ili_f_harj", "sha256"]).to_csv(OUT / "SHA_PANELEJ_R.csv", index=False)
    pd.DataFrame(sorted(R.SHA.items()), columns=["put", "sha256"]).to_csv(OUT / "SHA_ISTOCHNIKOV_R.csv", index=False)
    O.zapisat(sv, bez, pk, sd, pm, a, R.SHA, OUT)
    utechka = sd[sd["verdikt"] == "утечка?"]
    pd.set_option("display.width", 200, "display.max_rows", 500)
    print(sv.assign(sovpalo=sv["sovpalo"].map({True: "да", False: "НЕТ"})).to_string(index=False))
    print("подмена данных после d (различий):", pm)
    print("утечка?:", list(utechka["stolbec"] + "/h" + utechka["h"].astype(str)) or "нет")
    ok = bool(sv["sovpalo"].all() and det and not len(utechka) and not any(pm.values()))
    print(f"панелей {len(a)}; пересборка побайтно одинакова: {det}; М17 сверено {len(sv)}, совпало {int(sv['sovpalo'].sum())}; итог: {'ВСЁ СОВПАЛО' if ok else 'ЕСТЬ РАСХОЖДЕНИЯ'}")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--build"]:
        for r in sobrat():
            print(*r)
    elif sys.argv[1:] == ["--check"]:
        sys.exit(check())
    else:
        print(__doc__)
