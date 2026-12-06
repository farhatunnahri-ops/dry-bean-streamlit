import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Prediksi Jenis Kacang Dry Bean",
    page_icon="🫘",
    layout="wide"
)

MODEL_PATH = Path(__file__).parent / "dry_bean_model.joblib"

st.title("🫘 Klasifikasi Jenis Kacang Kering (Dry Bean)")
st.write(
    "Aplikasi prediksi varietas kacang kering menggunakan model "
    "Machine Learning yang telah dilatih dari dataset Dry Bean."
)

if not MODEL_PATH.exists():
    st.error(
        "File dry_bean_model.joblib belum ditemukan. "
        "Simpan model dari notebook, lalu letakkan file tersebut "
        "satu folder dengan app.py."
    )
    st.stop()

try:
    data = joblib.load(MODEL_PATH)
    model = data["model"]
    class_names = data["class_names"]
    feature_names = data["feature_names"]
    defaults = data["defaults"]
except Exception as e:
    st.error(f"Model gagal dibaca: {e}")
    st.stop()

st.subheader("1. Masukkan karakteristik kacang")
st.caption(
    "Isi 16 fitur geometri biji kacang sesuai hasil pengukuran. "
    "Nilai awal diisi menggunakan median data pelatihan dan dapat diubah."
)

with st.form("form_prediksi"):
    cols = st.columns(4)
    values = {}

    for i, feature in enumerate(feature_names):
        with cols[i % 4]:
            default_value = float(defaults[feature])
            values[feature] = st.number_input(
                feature,
                value=default_value,
                format="%.6f",
                key=f"feature_{i}"
            )

    submitted = st.form_submit_button(
        "🔍 Prediksi Jenis Kacang",
        use_container_width=True
    )

if submitted:
    input_df = pd.DataFrame(
        [[values[col] for col in feature_names]],
        columns=feature_names
    )

    try:
        prediction = model.predict(input_df)[0]
        predicted_class = class_names[int(prediction)]

        st.success("Prediksi berhasil dilakukan!")
        st.markdown("### Hasil klasifikasi")
        st.metric("Jenis kacang yang diprediksi", str(predicted_class))
        st.info(
            "Hasil ini merupakan prediksi model berdasarkan 16 fitur "
            "yang dimasukkan, bukan identifikasi visual dari foto."
        )
    except Exception as e:
        st.error(f"Terjadi kesalahan saat prediksi: {e}")

st.divider()
st.subheader("2. Prediksi banyak data sekaligus")
st.write(
    "Unggah file CSV atau Excel yang memiliki kolom fitur sama "
    "dengan data pelatihan."
)

uploaded_file = st.file_uploader(
    "Pilih file CSV atau XLSX",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:
    try:
        if uploaded_file.name.lower().endswith(".csv"):
            batch_df = pd.read_csv(uploaded_file)
        else:
            batch_df = pd.read_excel(uploaded_file)

        missing_cols = [c for c in feature_names if c not in batch_df.columns]

        if missing_cols:
            st.error("Kolom berikut belum ada di file: " + ", ".join(missing_cols))
        else:
            X_batch = batch_df[feature_names].apply(pd.to_numeric, errors="coerce")
            predictions = model.predict(X_batch)
            result_df = batch_df.copy()
            result_df["Hasil_Prediksi"] = [
                class_names[int(p)] for p in predictions
            ]

            st.success(f"Berhasil memprediksi {len(result_df)} baris data.")
            st.dataframe(result_df, use_container_width=True)

            csv = result_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "⬇️ Unduh hasil prediksi CSV",
                data=csv,
                file_name="hasil_prediksi_dry_bean.csv",
                mime="text/csv"
            )
    except Exception as e:
        st.error(f"File tidak dapat diproses: {e}")

st.divider()
st.caption("Proyek UAS Big Data dan Machine Learning — Klasifikasi Dry Bean.")
