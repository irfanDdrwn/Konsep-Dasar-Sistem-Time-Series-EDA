import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")
st.set_page_config(page_title="EDA Time Series", layout="wide")
st.title("Jurnal EDA Time Series")
st.caption("Bawaan: jumlah penumpang maskapai bulanan 1949-1960. Anda dapat mengunggah CSV sendiri.")

berkas = st.sidebar.file_uploader("Unggah CSV", type="csv")
df = pd.read_csv(berkas if berkas else "airline-passengers.csv")
kol_tgl = st.sidebar.selectbox("Kolom tanggal", df.columns, index=0)
kol_nilai = st.sidebar.selectbox("Kolom nilai", [c for c in df.columns if c != kol_tgl], index=0)
df[kol_tgl] = pd.to_datetime(df[kol_tgl], errors="coerce")
s = df.dropna(subset=[kol_tgl]).set_index(kol_tgl)[kol_nilai].sort_index()
frek = st.sidebar.selectbox("Frekuensi data", ["MS (bulanan)", "D (harian)", "W (mingguan)", "QS (kuartalan)"], index=0).split()[0]
s = s.asfreq(frek)
metode = st.sidebar.selectbox("Isi nilai kosong", ["Interpolasi linear", "Forward fill", "Backward fill"])
n_kosong = int(s.isna().sum())
s = s.interpolate() if metode.startswith("Interp") else (s.ffill() if metode.startswith("Forward") else s.bfill())
periode = st.sidebar.number_input("Periode musiman", 2, 400, 12)
model = st.sidebar.radio("Model dekomposisi", ["multiplicative", "additive"])
jendela = st.sidebar.slider("Jendela rolling", 2, max(3, min(60, len(s) // 3)), min(12, max(3, len(s) // 3)))

c1, c2, c3 = st.columns(3)
c1.metric("Jumlah data", len(s)); c2.metric("Nilai kosong (ditambal)", n_kosong); c3.metric("Rentang", f"{s.index.min():%Y-%m} s.d. {s.index.max():%Y-%m}")

tab1, tab2, tab3, tab4 = st.tabs(["1. Visual", "2. Resampling", "3. Dekomposisi", "4. Stasioneritas"])
with tab1:
    fig, ax = plt.subplots(figsize=(10, 3.8)); ax.plot(s); ax.grid(alpha=0.4); st.pyplot(fig)
with tab2:
    aturan = st.selectbox("Resample ke", ["QS (kuartalan)", "YS (tahunan)", "MS (bulanan)", "W (mingguan)"]).split()[0]
    r = s.resample(aturan).mean()
    fig, ax = plt.subplots(figsize=(10, 3.8)); ax.plot(s, color="lightgray", label="asli"); ax.plot(r, color="darkorange", label=f"rata-rata {aturan}"); ax.legend(); ax.grid(alpha=0.4); st.pyplot(fig)
with tab3:
    if len(s) < 2 * periode:
        st.warning("Data kurang dari dua periode musiman.")
    else:
        if model == "multiplicative" and (s <= 0).any():
            st.warning("Model multiplicative memerlukan nilai positif; pakai additive."); model = "additive"
        fig = seasonal_decompose(s, model=model, period=int(periode)).plot(); fig.set_size_inches(10, 7); fig.tight_layout(); st.pyplot(fig)
with tab4:
    rm, rs = s.rolling(jendela).mean(), s.rolling(jendela).std()
    fig, ax = plt.subplots(figsize=(10, 3.8)); ax.plot(s, color="lightsteelblue", label="asli"); ax.plot(rm, color="red", label="rolling mean"); ax.plot(rs, color="black", label="rolling std"); ax.legend(); ax.grid(alpha=0.4); st.pyplot(fig)
    pilih = {"Data asli": s}
    if (s > 0).all():
        pilih["Log + diff musiman + diff biasa"] = np.log(s).diff(int(periode)).diff().dropna()
    pilih["Diff biasa"] = s.diff().dropna()
    baris = []
    for nama, x in pilih.items():
        if len(x) > 20:
            a = adfuller(x, autolag="AIC"); baris.append([nama, round(a[0], 3), round(a[1], 4), "Stasioner" if a[1] < 0.05 else "Tidak stasioner"])
    st.dataframe(pd.DataFrame(baris, columns=["Transformasi", "Statistik ADF", "p-value", "Kesimpulan (5%)"]), hide_index=True)
