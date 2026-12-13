"""Р4-T2019: генератор таблицы — строки точная/рекомендованная, гибрид «после цикла 4», формат чисел, оговорка (58)."""
from models_v2.gl3v.t2019 import render, spec


def _u(model, tag, h, pool, kl="KL1"):
    return {"id": f"T2019.X.{tag}", "model": model, "tag": tag, "h": h, "kl": kl, "series_id": "US.L4", "n_inputs": 23.0, "seeds": 3,
            "n": 4284, "n_tickers": 17, "pool": pool, "m17": pool}


def _rows():
    units = [_u("LightGBM", "exact", h, 0.3 + h / 100) for h in spec.HS] + [_u("LightGBM", "rec", h, 0.4 + h / 100) for h in spec.HS] \
        + [_u("HAR-J", "both", h, 0.5) for h in spec.HS] + [_u("LSTM", "m7", h, 0.6, "KL0") for h in spec.HS]
    hist = {("LightGBM", 1): 0.29, ("LightGBM", 5): 0.382, ("LightGBM", 22): 0.455, ("Гибрид", 1): 0.276, ("Гибрид", 5): 0.373, ("Гибрид", 22): 0.441}
    return render.build_rows(units, {("LightGBM", 1): {"pool": 0.2898, "m17": 0.2898}}, hist)


def test_hybrid_rows_and_order():
    rows = _rows()
    assert [r["model"] for r in rows if r["tag"] == "later"] == ["Гибрид"] * 3
    assert [r["model"] for r in rows][:3] == ["Гибрид"] * 3
    assert [r["tag"] for r in rows if r["model"] == "LightGBM"][:3] == ["exact"] * 3


def test_md_exact_and_rec_rows_both_goes_to_both_and_historic_three_decimals():
    md = render.to_md(_rows(), [], None)
    assert "(58)" in md and "не вне выборки отбора" in md
    assert "| LightGBM | точная | 0,3100 | 0,3500 | 0,5200 | 0,290 | 0,382 | 0,455 |" in md
    assert "| LightGBM | рекомендованная | 0,4100 | 0,4500 | 0,6200 | 0,290 | 0,382 | 0,455 |" in md
    assert "| HAR-J | точная = рекомендованная | 0,5000 | 0,5000 | 0,5000 |" in md
    assert "| Гибрид | будет после цикла 4 | — | — | — | 0,276 | 0,373 | 0,441 |" in md
    assert "US.L4" in md  # id ряда не получает десятичной запятой


def test_csv_has_both_aggregations_and_n():
    txt = render.to_csv(_rows())
    head = txt.splitlines()[0].split(",")
    assert {"qlike_pool", "qlike_m17", "n", "diss_t35", "tag"} <= set(head)
    assert "4284" in txt
