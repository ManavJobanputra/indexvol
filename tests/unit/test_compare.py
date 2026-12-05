"""The pre-registered model-selection rule. SYNTHETIC inputs only."""

from conftest import make_synthetic_frame

from indexvol.compare import choose, compare_snapshot, split_sessions


def _row(vp, bf=0, cal=0, bound=0):
    return {"median_volpts": vp, "butterfly": bf, "calendar": cal, "on_bound": bound, "n": 10}


def test_split_is_chronological_halves():
    sel, rep = split_sessions(["2026-01-05", "2026-01-02", "2026-01-07", "2026-01-06"])
    assert sel == ["2026-01-02", "2026-01-05"] and rep == ["2026-01-06", "2026-01-07"]


def test_rule_excludes_models_with_arbitrage_and_never_picks_pchip():
    rows = {"raw_svi": _row(0.05, bf=3), "svi_vega": _row(0.12), "svi_iv": _row(0.10, cal=1),
            "ssvi_iv": _row(0.20), "pchip": {"median_volpts": 0.01, "n": 10}}
    d = choose({"ALL": rows})
    assert d["chosen"] == "svi_vega"
    assert "pchip" not in d["eligible"] and "raw_svi" not in d["eligible"]


def test_rule_tie_prefers_fewer_parameters_then_fewer_bound_hits():
    rows = {"svi_vega": _row(0.100, bound=0), "svi_none": _row(0.103, bound=5),
            "ssvi_iv": _row(0.104)}
    assert choose({"ALL": rows})["chosen"] == "ssvi_iv"
    rows = {"svi_vega": _row(0.100, bound=7), "svi_none": _row(0.103, bound=2)}
    assert choose({"ALL": rows})["chosen"] == "svi_none"


def test_every_model_is_scored_on_the_same_points():
    df = make_synthetic_frame(smile=lambda k, a: a + 0.3 * k * k - 0.1 * k,
                              expiries=(("2025-11-20", 0.15), ("2025-12-03", 0.16)))
    out = compare_snapshot(df, "NIFTY", "2025-11-03", models=("svi_vega", "ssvi_iv"))
    sizes = {m: p["volpts"].size for m, p in out["points"].items()}
    assert set(sizes) == {"svi_vega", "ssvi_iv", "pchip"}
    assert len(set(sizes.values())) == 1 and sizes["pchip"] > 10
