"""Таблица 2.9 (docx 2.7): архитектура LSTM и GRU — первоначальные параметры против фактических в models_v2/gl3v/m7 (разбор исходника m7/nn.py и литералов m7/spec.py)."""
from __future__ import annotations

import re

from . import src


def _grab(text: str, pat: str):
    m = re.search(pat, text)
    if not m:
        raise ValueError(f"в m7/nn.py не найден шаблон {pat!r}")
    return m.groups()


def facts() -> dict:
    nn = (src.GL / "m7/nn.py").read_text()
    sp = src.GL / "m7/spec.py"
    hid, lay, drop = _grab(nn, r"nn\.GRU\)\(n_in, (\d+), (\d+), dropout=([\d.]+)")
    (out_in,) = _grab(nn, r"nn\.Linear\((\d+), 1\)")
    (lr,) = _grab(nn, r"Adam\(net\.parameters\(\), lr=([\d.e-]+)\)")
    (batch,) = _grab(nn, r"\.split\((\d+)\)")
    pat, fac = _grab(nn, r"ReduceLROnPlateau\(opt, patience=(\d+), factor=([\d.]+)\) if arch == \"lstm\"")
    (clip,) = _grab(nn, r"clip_grad_norm_\(net\.parameters\(\), ([\d.]+)\)")
    assert 'if arch == "lstm":\n                nn.utils.clip_grad_norm_' in nn, "клиппинг не только у LSTM"
    assert "nn.MSELoss()" in nn and "torch.optim.Adam" in nn
    return {"hidden": int(hid), "layers": int(lay), "dropout": float(drop), "out_in": int(out_in), "lr": float(lr), "batch": int(batch),
            "sch_patience": int(pat), "sch_factor": float(fac), "clip": float(clip), "epochs": src.literal(sp, "EPOCHS"),
            "patience": src.literal(sp, "PATIENCE"), "seq": src.literal(sp, "SEQ"), "features": src.literal(sp, "FC"),
            "seeds": src.literal(sp, "SEEDS")}


def _same(fact, orig: str) -> bool:
    """Совпадение значения кода со значением таблицы: числа — по значению («22 дня» = 22), текст — по началу строки."""
    if orig.strip() == "-":
        return str(fact) in ("нет", "-")
    nf, no = re.match(r"^[\d.]+(?:e-?\d+)?", str(fact)), re.match(r"^[\d.]+(?:e-?\d+)?", orig)
    if nf and no and not str(fact).startswith(("max_norm", "Linear")):
        return float(nf.group()) == float(no.group())
    return str(fact).strip() == orig.strip() or (orig not in ("-", "") and str(fact).startswith(orig) and "(" in str(fact)
                                                  and not str(fact).startswith("Linear"))


def n_params(arch: str, n_in: int, hid: int, layers: int) -> int:
    """Число обучаемых параметров nn.LSTM / nn.GRU (веса и два вектора смещений на слой) + Linear(hid, 1)."""
    g = 4 if arch == "LSTM" else 3
    tot = 0
    for i in range(layers):
        k = n_in if i == 0 else hid
        tot += g * hid * (k + hid) + 2 * g * hid
    return tot + hid + 1


def t29(slo: list) -> list:
    f = facts()
    o = {lab.split(": ", 1)[1]: v for lab, v in src.ishodnye("Таблица 2.7")}
    nf = len(f["features"])
    fact = {"hidden_size": (f["hidden"],) * 2, "num_layers": (f["layers"],) * 2, "dropout": (f["dropout"],) * 2,
            "sequence_length": (f["seq"],) * 2, "batch_size": (f["batch"],) * 2, "learning_rate": (f["lr"],) * 2,
            "epochs (max)": (f["epochs"],) * 2, "Early stopping patience": (f["patience"],) * 2,
            "LR scheduler": (f"ReduceLROnPlateau(patience={f['sch_patience']}, factor={f['sch_factor']}), по val-MSE", "нет"),
            "Gradient clipping": (f"max_norm = {f['clip']}", "нет"), "Оптимизатор": ("Adam",) * 2, "Функция потерь": ("MSE",) * 2,
            "Число признаков": (nf, nf), "Выходной слой": (f"Linear({f['out_in']} → 1)",) * 2}
    rows = []
    for lab, orig in o.items():
        name = lab
        a, b = fact[name]
        rows.append({"parameter": name, "lstm_orig": orig["LSTM"], "gru_orig": orig["GRU"], "lstm_fact": a, "gru_fact": b,
                     "differs": "нет" if _same(a, orig["LSTM"]) and _same(b, orig["GRU"]) else "да",
                     "source": "models_v2/gl3v/m7/nn.py, m7/spec.py", "docx_number": "2.7"})
    extra = [("число обучаемых параметров (расчёт по архитектуре)", "—", "—", n_params("LSTM", nf, f["hidden"], f["layers"]),
              n_params("GRU", nf, f["hidden"], f["layers"])),
             ("зёрна", "—", "—", ", ".join(map(str, f["seeds"])), ", ".join(map(str, f["seeds"]))),
             ("признаки (имена)", "21 (имена в docx не названы)", "21", ", ".join(f["features"]), ", ".join(f["features"]))]
    for p, a, b, c, d in extra:
        rows.append({"parameter": p, "lstm_orig": a, "gru_orig": b, "lstm_fact": c, "gru_fact": d, "differs": "—",
                     "source": "m7/spec.py (FC, SEEDS); расчёт n_params", "docx_number": "2.7"})
    for h in src.HORIZONS:
        by = {r["model"]: r for r in slo if r["model"] in ("LSTM", "GRU") and r["h"] == str(h)}
        rows.append({"parameter": f"число параметров по SLOZHNOST (h={h})", "lstm_orig": "—", "gru_orig": "—", "lstm_fact": by["LSTM"]["params"],
                     "gru_fact": by["GRU"]["params"], "differs": "сверка с расчётом", "source": src.rel(src.SLOZHNOST), "docx_number": "2.7"})
        rows.append({"parameter": f"время обучения шага, с (h={h})", "lstm_orig": "—", "gru_orig": "—", "lstm_fact": f"{float(by['LSTM']['time_fit']):.3f}",
                     "gru_fact": f"{float(by['GRU']['time_fit']):.3f}", "differs": "—", "source": src.rel(src.SLOZHNOST), "docx_number": "2.7"})
    return rows
