# Internal
import experiments.common.design as design
import experiments.numbers.stock_clock as stock_clock_numbers


def run(locked: float, stock: float, mhz: float) -> dict[str, float]:
    return {"locked": locked, "stock": stock, "mhz": mhz}


def test_values():
    found = {
        "popi": {
            "ftIDIR": run(40, 28, 2340),
            "Temporal-IDIR": run(1200, 1100, 1215),
            design.TEMPORAL_NO_CHAIN: run(360, 330, 1185),
        },
        "ccta": {
            "ftIDIR": run(40, 26, 2385),
            "Temporal-IDIR": run(2000, 1880, 1200),
            design.TEMPORAL_NO_CHAIN: run(360, 333, 1148),
        },
    }
    values = stock_clock_numbers.values(found)
    assert values["popi/locked-clock/speedup"] == "30"
    assert values["popi/stock-clock/speedup"] == "39"
    assert values["ccta/stock-clock/speedup"] == "72"
    assert values["stock-clock/ftidir/ratio"] == "0.65--0.70"
    assert values["stock-clock/ftidir/mhz"] == "2{,}340--2{,}385"
    assert values["stock-clock/temporal/mhz"] == "1{,}148--1{,}215"


def test_span_of_equal_values():
    assert (
        stock_clock_numbers.paper_numbers.span_of([0.701, 0.699], lambda r: f"{r:.2f}")
        == "0.70"
    )
