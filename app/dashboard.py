"""VisQC kalite kontrol paneli (Streamlit).

Çalıştırma:
    streamlit run app/dashboard.py
Canlı muayene uygulaması aynı anda çalışırken kayıtlar birkaç saniyede bir yenilenir.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from visqc.classes import NEU_CLASSES, TR_NAMES  # noqa: E402
from visqc.config import load_config, resolve_path  # noqa: E402
from visqc.storage import InspectionStore  # noqa: E402

st.set_page_config(page_title="VisQC Kalite Kontrol", layout="wide")

# Başka ayar dosyası: streamlit run app/dashboard.py -- --config configs/baska.yaml
_ap = argparse.ArgumentParser()
_ap.add_argument("--config", default=None)
cfg = load_config(_ap.parse_known_args()[0].config)
store = InspectionStore(resolve_path(cfg["storage"]["db_path"]))


def load_df() -> pd.DataFrame:
    rows = store.all()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"])
    df["Karar"] = df["verdict"].map({"OK": "KABUL", "NOK": "RED"})
    df["Hatalar"] = df["defects"].apply(lambda d: ", ".join(TR_NAMES.get(k, k) for k in d) or "—")
    return df


st.title("VisQC — Görsel Kalite Kontrol Paneli")

with st.sidebar:
    st.header("Filtreler")
    today = date.today()
    date_range = st.date_input("Tarih aralığı", (today - timedelta(days=7), today))
    verdicts = st.multiselect("Karar", ["KABUL", "RED"], default=["KABUL", "RED"])
    classes = st.multiselect("Hata türü", NEU_CLASSES, format_func=lambda c: TR_NAMES.get(c, c))
    refresh = st.toggle("Otomatik yenile (3 sn)", value=True)


@st.fragment(run_every="3s" if refresh else None)
def body() -> None:
    df = load_df()
    if df.empty:
        st.info("Henüz muayene kaydı yok. `python app/live_inspection.py` ile muayene başlatın.")
        return

    f = df[df["Karar"].isin(verdicts)]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = date_range
        f = f[(f["ts"].dt.date >= start) & (f["ts"].dt.date <= end)]
    if classes:
        f = f[f["defects"].apply(lambda d: any(c in d for c in classes))]

    total = len(f)
    n_nok = int((f["verdict"] == "NOK").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Muayene edilen parça", total)
    c2.metric("KABUL", total - n_nok)
    c3.metric("RED", n_nok)
    c4.metric("Red oranı", f"%{100 * n_nok / total:.1f}" if total else "—")

    left, right = st.columns(2)
    with left:
        st.subheader("Hata türü dağılımı (RED parçalar)")
        counts = {TR_NAMES[c]: int(f["defects"].apply(lambda d, c=c: c in d).sum()) for c in NEU_CLASSES}
        st.bar_chart(pd.Series(counts, name="Parça sayısı"))
    with right:
        st.subheader("Saatlik muayene")
        if total:
            hourly = f.set_index("ts").groupby([pd.Grouper(freq="h"), "Karar"]).size().unstack(fill_value=0)
            st.bar_chart(hourly)

    st.subheader("Muayene kayıtları")
    table = f.sort_values("ts", ascending=False)[
        ["id", "ts", "Karar", "Hatalar", "max_conf", "n_defect_frames", "n_frames", "lighting", "model", "latency_ms"]
    ].rename(
        columns={
            "id": "Muayene kimliği",
            "ts": "Zaman",
            "max_conf": "En yüksek güven",
            "n_defect_frames": "Hatalı kare",
            "n_frames": "Kare",
            "lighting": "Aydınlatma",
            "model": "Model",
            "latency_ms": "Çıkarım (ms)",
        }
    )
    st.dataframe(table, width="stretch", hide_index=True)
    st.download_button(
        "CSV olarak indir",
        f.drop(columns=["defects"]).to_csv(index=False).encode("utf-8-sig"),
        file_name="visqc_muayeneler.csv",
        mime="text/csv",
    )

    st.subheader("Kayıt görüntüsü")
    if total:
        sel = st.selectbox("Muayene kimliği", table["Muayene kimliği"].tolist())
        rec = f[f["id"] == sel].iloc[0]
        if rec["image_path"] and Path(rec["image_path"]).exists():
            st.image(rec["image_path"], caption=f"{sel} — {rec['Karar']} — {rec['Hatalar']}", width=640)
        else:
            st.caption("Bu kayıt için görüntü yok.")


body()
