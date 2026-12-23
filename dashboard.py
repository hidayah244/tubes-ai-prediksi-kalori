"""Jalankan dengan py -m streamlit run dashboard.py."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"

def estimate(model, values):
    return model["intercept"] + sum(values[k]*w for k,w in model["weights"].items())

def main():
    st.set_page_config(page_title="CaloriePredict", page_icon="⚡", layout="wide")
    st.markdown("""
    <style>
    .block-container {max-width:1220px;padding-top:4rem;padding-bottom:2rem}
    .cp-tag {font-size:.76rem;font-weight:700;letter-spacing:.13em;opacity:.8}
    .cp-card {padding:1.55rem;border-radius:20px;color:#f4fffa;
      background:radial-gradient(ellipse at 105% 5%,#15665a,transparent 67%),#0b292d}
    .cp-card strong {font-size:clamp(2.2rem,5vw,4.2rem);letter-spacing:-.045em;color:#a0f5cb}
    .cp-card small {font-size:1rem;color:#d5ece6}
    .cp-line {border-top:1px solid #ffffff38;padding-top:.85rem;margin-top:.5rem}
    .cp-card svg {float:right;width:32%;max-width:134px}
    </style>
    <div class="cp-tag">Kelompok 8 &nbsp; / &nbsp; KECERDASAN BUATAN</div>
    """, unsafe_allow_html=True)
    st.title("CaloriePredict")
    st.caption("Estimasi kalori per sesi olahraga · Regresi linear berganda")
    required = ["model.json","duration.csv","counts.csv","test_metrics.csv","cv_summary.csv"]
    missing = [f for f in required if not (R/f).is_file()]
    if missing:
        st.error("Belum tersedia di results: " + ", ".join(missing) + ". Jalankan training.py lalu evaluation.py.")
        st.stop()
    model = json.loads((R/"model.json").read_text(encoding="utf-8"))
    counts = pd.read_csv(R/"counts.csv").iloc[0]
    total, negative = int(counts.total), int(counts.negative)
    metrics = pd.read_csv(R/"test_metrics.csv").set_index("Metode")
    m = metrics.loc["Model A"]
    calc, report, explore = st.tabs(["Prediksi", "Evaluasi model", "Eksplorasi data"])
    with calc:
        left, right = st.columns([5,4], gap="large")
        with left:
            st.subheader("Profil pengguna")
            st.caption("Rentang isian mengikuti nilai minimum dan maksimum data latih.")
            a,b = st.columns(2)
            g = a.selectbox("Jenis kelamin", ["Perempuan","Laki-laki"])
            age = b.number_input("Usia (tahun)",20,79,28)
            h = a.number_input("Tinggi (cm)",123,222,164)
            w = b.number_input("Berat (kg)",36,132,59)
            st.subheader("Sesi olahraga")
            a,b = st.columns(2)
            hr = a.number_input("Detak jantung (bpm)",67,128,90)
            temp = b.number_input("Suhu tubuh (°C)",37.1,41.5,39.5,0.1)
            dur = st.slider("Durasi olahraga (menit)",1,30,9)
        values = dict(Gender=int(g=="Laki-laki"), Age=age, Height=h, Weight=w,
                      Heart_Rate=hr, Body_Temp=temp, Duration=dur)
        raw = estimate(model, values)
        with right:
            label = f"{raw:.1f}".replace(".", ",") if raw >= 0 else "Tidak valid"
            unit = "kcal" if raw >= 0 else ""
            st.markdown(f"""
            <div class="cp-card">
            <svg viewBox="0 0 140 60" aria-hidden="true"><path d="M1 34 H35 L46 21 L59 48 L76 5 L90 38 L99 26 L107 34 H139"
            fill="none" stroke="#a0f5cb" stroke-width="3" stroke-linejoin="round"/></svg>
            <div class="cp-tag">ESTIMASI SESI</div>
            <strong>{label}</strong> <small>{unit}</small>
            <div class="cp-line">{dur} menit &nbsp; · &nbsp; {hr} bpm &nbsp; · &nbsp; {temp:.1f} °C</div></div>
            """, unsafe_allow_html=True)
            if raw < 0:
                st.warning(f"Keluaran model {raw:.2f} kcal tidak dapat digunakan sebagai estimasi.")
            if dur <= 7:
                st.caption("Pada pengujian, sebagian sesi 1–7 menit menghasilkan prediksi negatif.")
            st.caption(f"Rata-rata selisih absolut pada data uji {m.MAE:.2f} kcal. Kesalahan tiap sesi bisa lebih besar.")
            ref = pd.read_csv(R/"duration.csv").set_index("Duration").loc[dur]
            with st.container(border=True):
                st.markdown(f"**Pembanding untuk durasi {dur} menit**")
                st.write(f"Median {ref['median']:g} kcal · 50% nilai tengah berada di antara {ref.q1:g} dan {ref.q3:g} kcal.")
                st.caption(f"Dari {int(ref['size'])} sesi data latih dengan durasi sama. Profil dan intensitas bisa berbeda.")
            with st.expander("Cara model menghitung hasil"):
                st.write("Model menjumlahkan konstanta dan hasil kali setiap input dengan koefisiennya.")
                st.write(f"Konstanta = {model['intercept']:.4f}")
                coef = pd.Series(model["weights"])
                x = pd.Series(values).reindex(coef.index)
                st.dataframe(pd.DataFrame({"Input":x,"Koefisien":coef,"Hasil kali":x*coef}).round(4))
                st.caption("Gender dikodekan 0 untuk perempuan dan 1 untuk laki-laki. Koefisien tidak menunjukkan sebab-akibat.")
                st.write(f"Hasil mentah = {raw:.4f} kcal")
        st.caption("Demo akademik · Estimasi berubah otomatis saat input diubah. Kombinasi input yang jarang muncul dapat menghasilkan estimasi kurang andal.")
    with report:
        st.subheader(f"Model A · {total:,} sesi uji")
        cols = st.columns(3)
        for c,key in zip(cols,["MAE","RMSE","R2"]):
            c.metric("R²" if key=="R2" else key, f"{m[key]:.4f}" + ("" if key=="R2" else " kcal"))
        st.write(f"Prediksi negatif: {negative} dari {total} ({100*negative/total:.2f}%). Metrik menggunakan hasil mentah.")
        st.dataframe(metrics.round(4))
        if (R/"test_diagnostics.png").exists():
            st.image(str(R/"test_diagnostics.png"))
        st.caption("Residual = aktual dikurangi prediksi. Pola U menunjukkan model cenderung meremehkan nilai di kedua ujung rentang prediksi.")
        st.subheader("Validasi silang 5 fold pada data latih")
        st.dataframe(pd.read_csv(R/"cv_summary.csv").set_index("Model").round(4))
        st.caption("A: seluruh fitur · B: durasi, detak jantung dan suhu · C: durasi saja")
    with explore:
        plots = {"Korelasi":"heatmap","Hubungan fitur":"scatter_plot","Distribusi":"histogram","Pencilan":"boxplot","Korelasi dengan kalori":"feature_correlation"}
        key = st.selectbox("Grafik data latih",list(plots))
        path = R/(plots[key]+".png")
        if path.exists():
            st.image(str(path))
        else:
            st.info("Jalankan py src/eda.py untuk membuat grafik ini.")

if __name__ == "__main__":
    main()
