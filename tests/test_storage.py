from datetime import datetime

from visqc.decision import NOK, OK, PartResult
from visqc.storage import InspectionStore


def test_ids_are_sequential_per_day_and_records_round_trip(tmp_path):
    store = InspectionStore(tmp_path / "x.db")
    ts = datetime(2026, 12, 8, 10, 0, 0)
    a = store.add(PartResult(OK, 5, 0, 0.0), ts=ts, lighting="L1_led", model="m@640")
    b = store.add(
        PartResult(NOK, 5, 3, 0.91, {"scratches": 0.91, "patches": 0.6}, 2),
        ts=ts,
        latency_ms=42.5,
    )
    c = store.add(PartResult(OK, 5, 0, 0.0), ts=datetime(2026, 12, 9, 9, 0, 0))
    assert (a, b, c) == ("P20261208-0001", "P20261208-0002", "P20261209-0001")
    assert store.count() == 3

    rows = {r["id"]: r for r in store.all()}
    assert rows[b]["verdict"] == "NOK"
    assert rows[b]["defects"] == {"scratches": 0.91, "patches": 0.6}
    assert rows[b]["defect_classes"] == "scratches,patches"
    assert rows[a]["lighting"] == "L1_led"

    store.set_image_path(a, "img/a.jpg")
    assert {r["id"]: r for r in store.all()}[a]["image_path"] == "img/a.jpg"


def test_store_reopens_existing_db(tmp_path):
    path = tmp_path / "y.db"
    InspectionStore(path).add(PartResult(OK, 1, 0, 0.0))
    assert InspectionStore(path).count() == 1
