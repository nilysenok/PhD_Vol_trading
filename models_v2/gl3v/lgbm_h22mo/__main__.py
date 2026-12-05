"""CLI листа В20-MON. Из корня копии:

python3 -W ignore -m models_v2.gl3v.lgbm_h22mo --data-root R (--base | --table | --check)
python3 -W ignore -m models_v2.gl3v.lgbm_h22mo --check-cards

--base — известные ответы (ENS.K 0,434424; BAG 0,459742; диагностика: «только MON» 0,426707, «только F3» 0,521731, MON полный 0,407841); --table — запись таблиц и dev-рядов версий;
--check — сверка с записанным, проверки (вес F3 = 0, PIT слоёв, даты), ничего не пишет. Неизвестный аргумент, --gate, --full и несколько режимов — отказ (rc 2) без записи.
"""
from __future__ import annotations

import hashlib
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

MODES = ("--base", "--table", "--check", "--check-cards")


def parse(a: list) -> tuple:
    """(режим, data-root) или (None, сообщение)."""
    bad = [x for x in a if x in ("--gate", "--full")]
    if bad:
        return None, f"отказ: {bad[0]} в этом листе не запускается (только dev)"
    mode, root, i = [], None, 0
    while i < len(a):
        if a[i] in MODES:
            mode.append(a[i])
        elif a[i] == "--data-root" and i + 1 < len(a):
            root, i = a[i + 1], i + 1
        else:
            return None, f"отказ: неизвестный аргумент {a[i]!r}"
        i += 1
    if len(mode) != 1 or (root is None and mode[0] != "--check-cards"):
        return None, "использование: --data-root R (--base | --table | --check); --check-cards"
    return mode[0], root


def cards_bad() -> list:
    """Расхождения (пусто — OK): sha карточки и PORYADOK = REGISTR.md; регистрация раньше mtime любого файла данных и таблиц листа."""
    from models_v2.gl3v.lgbm_h22mo import outputs as O
    reg = (O.DOC / "REGISTR.md").read_text()
    bad = []
    for fid, rel, sha in re.findall(r"^\| (\S+) \| `([^`]+)` \| ([0-9a-f]{64}) \|", reg, re.M):
        p = O.MS.store.REPO / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            bad.append(f"{fid}: sha не совпал")
    m = re.search(r"REGISTERED_AT: (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) MSK", reg)
    if not m:
        return bad + ["нет REGISTERED_AT"]
    t0 = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone(timedelta(hours=3))).timestamp()
    files = (list(O.OUT.glob("*")) if O.OUT.exists() else []) + [O.DOC / f for f in O.FILES if (O.DOC / f).exists()]
    return bad + [f"{p.name}: старше регистрации" for p in sorted(files) if p.stat().st_mtime < t0]


def base(R: dict) -> int:
    from models_v2.gl3v.lgbm_h22bag import score as SC
    from models_v2.gl3v.lgbm_h22mo import score as MS
    from models_v2.gl3v.lgbm_h22n import ens
    D, S = R["D"], R["S"]
    got = {"ENS.K": ens.own_m17(D, S["ENS.ALL"]), "BAG": ens.own_m17(D, S["BAG.ALL"]), "MON.only": ens.own_m17(D, S["BAGM.ALL"]), "F3.only": ens.own_m17(D, S["BAGFo.ALL"]), "MON.full": ens.own_m17(D, S["MONfull.ALL"])}
    ok = True
    for k, v in MS.KNOWN.items():
        good = abs(got[k] - v) < MS.TOL
        ok = ok and good
        print(f"base: {k}: {got[k]:.6f} (ожидается {v}) {'OK' if good else 'НЕ СОШЛОСЬ'}")
    b = SC.base_line(R["w"])
    print(f"base: слои этого листа к конвейеру ENS.K: max |Δ ln F| ENS {b['dlnf_ens']}, K1 {b['dlnf_k1']}")
    ok = ok and b["dlnf_ens"] == 0.0 and b["dlnf_k1"] == 0.0
    print("base: OK" if ok else "base: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1


def checks(R: dict) -> bool:
    """Вес F3 = 0 под слоями = BAGM; PIT слоёв на ряде «только MON» (изменение будущего не меняет прошлое); даты и имена прочитанных файлов."""
    from models_v2.gl3v.lgbm_h22mo import define as DM, score as MS
    from models_v2.gl3v.lgbm_h22n import ens
    D, S, e, rd = R["D"], R["S"], R["e"], R["rd"]
    f3, mon = rd.member("F3", DM.B_ALL)[0], rd.member("MON", DM.B_ALL)[0]
    d0 = float(np.abs(np.log(ens.layered(e, DM.pre_mix(f3, mon, 0.0))) - np.log(S["BAGM.ALL"])).max())
    d1 = float(np.abs(np.log(ens.layered(e, DM.pre_mix(f3, mon, 1.0))) - np.log(S["BAGFo.ALL"])).max())
    print(f"weight0: max |Δ ln F| (вес F3 = 0 против ряда «только MON» под слоями) = {d0}; weight1 (вес F3 = 1 против «только F3») = {d1}")
    pre, _ = MS.pre_of(rd, "MON", DM.B_ALL)
    past = (D["date"] < "2020-01-01").to_numpy()
    mut = np.where(~past, pre * 1.5, pre)
    lm = ens.layered(e, mut)
    dp = float(np.abs(np.log(lm)[past] - np.log(S["BAGM.ALL"])[past]).max())
    dq = float(np.abs(np.log(lm)[~past] - np.log(S["BAGM.ALL"])[~past]).max())
    print(f"pit: max |Δ ln F| на строках до 2020 при изменении ряда с 2020 года = {dp} (должно быть 0); на самих строках с 2020 года = {dq:.4f} (должно быть > 0: изменение дошло)")
    L = rd.log
    names = sorted({x["file"] for x in L})
    mx = (max(x["max_tp_fit"] for x in L), max(x["max_date_test"] for x in L), D["tp"].max().date(), D["date"].max().date())
    bad = [n for n in names if any(w in n for w in ("full", "gate", "vorota"))]
    print(f"bounds: max t⁺ обучения {mx[0]}, max дата теста (мета) {mx[1]}, max t⁺ кадра {mx[2]}, max дата кадра {mx[3]}; прочитано пар npy+json {len(names)} (MON {sum(x['member'] == 'MON' for x in L)}, "
          f"F3 {sum(x['member'] == 'F3' for x in L)}), запрещённых имён {len(bad)}")
    ok = d0 == 0.0 and d1 == 0.0 and dp == 0.0 and dq > 0.0 and max(mx[:2]) <= "2021-12-31" and max(mx[2:]) <= DM.CUT_DEV.date() and not bad and len(names) == 480
    return ok


def main(a: list) -> int:
    mode, root = parse(a)
    if mode is None:
        print(root)
        return 2
    if mode == "--check-cards":
        bad = cards_bad()
        print("cards: OK" if not bad else f"cards: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    from models_v2.gl3v.lgbm_h22mo import outputs as O, score as MS
    R = MS.build(root)
    if mode == "--base":
        return base(R)
    T = O.texts(R)
    V_, info = O.verdict(R)
    print(O.show(O.sheet(R)), O.show(O.summary(R)), O.show(V_), sep="\n")
    if mode == "--table":
        O.OUT.mkdir(parents=True, exist_ok=True)
        for n, t in T.items():
            (O.DOC / n).write_text(t)
        D = R["D"]
        for n in ("BAGM", "BAGMK1", "BAGFo"):
            D[["date", "ticker", "rv"]].assign(f=R["S"][f"{n}.ALL"]).to_parquet(O.OUT / f"{n}_ALL.h22.dev.parquet", index=False)
        print("write:", *T)
        return 0
    ok = checks(R)
    bad = [n for n, t in T.items() if not (O.DOC / n).exists() or (O.DOC / n).read_text() != t]
    print("check: OK" if ok and not bad else f"check: РАСХОЖДЕНИЕ {bad}{'' if ok else ' (проверки веса / PIT / дат)'}")
    return 0 if ok and not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
