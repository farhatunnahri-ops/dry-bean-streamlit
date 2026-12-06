from pathlib import Path
import io
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

st.set_page_config(page_title="Dry Bean | Klasifikasi ML", page_icon="🫘", layout="wide")

FEATURES = [
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
    "AspectRation", "Eccentricity", "ConvexArea", "EquivDiameter",
    "Extent", "Solidity", "roundness", "Compactness",
    "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4"
]
TARGET = "Class"
RANDOM_STATE = 42
# Lokasi folder ditentukan dari posisi file app.py.
BASE_DIR = Path(__file__).resolve().parent
DATA_PATHS = [
    BASE_DIR / "data" / "Dry_Bean_Dataset.xlsx",
    BASE_DIR / "data" / "Dry_Bean_Dataset.csv",
    BASE_DIR / "Dry_Bean_Dataset.xlsx",
    BASE_DIR / "Dry_Bean_Dataset.csv",
]

# DEBUG: Memeriksa lokasi dataset
st.write("Lokasi app.py:", str(BASE_DIR))
st.write("Pemeriksaan file dataset:")

for path in DATA_PATHS:
    st.write(str(path), "✅ DITEMUKAN" if path.exists() else "❌ TIDAK DITEMUKAN")

st.markdown("""
<style>
.block-container {padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1450px;}
.hero {padding: 1.5rem 1.7rem; border-radius: 18px;
       background: linear-gradient(120deg,#102a43,#176b63); color:white; margin-bottom:1.2rem;}
.hero h1 {color:white; margin:0; font-size:2.15rem;}
.hero p {color:#d9f4ef; margin:.45rem 0 0 0;}
[data-testid="stMetric"] {background:#f8fafc; border:1px solid #e2e8f0;
                         padding:12px 14px; border-radius:12px;}
</style>
<div class="hero">
<h1>🫘 Prediksi Jenis Kacang Dry Bean</h1>
<p>Sistem klasifikasi multikelas menggunakan Machine Learning berdasarkan 16 fitur geometri biji kacang.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_data
def load_dataset():
    for path in DATA_PATHS:
        if path.exists():
            if path.suffix.lower() == ".csv":
                df = pd.read_csv(path)
            else:
                df = pd.read_excel(path)
            return df, str(path)
    return None, None


def read_uploaded_table(file):
    if file.name.lower().endswith(".csv"):
        return pd.read_csv(file)
    return pd.read_excel(file)


def build_pipeline(estimator):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])


def model_candidates():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "SVM (RBF)": SVC(C=10, gamma="scale", probability=True, random_state=RANDOM_STATE),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    }


@st.cache_resource
def train_default_model(data):
    """Melatih model SVM bawaan sekali per versi dataset di server."""
    clean = data[FEATURES + [TARGET]].copy()
    for col in FEATURES:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    clean[TARGET] = clean[TARGET].astype("string").str.strip()
    clean = clean.dropna(subset=[TARGET]).drop_duplicates().reset_index(drop=True)

    encoder = LabelEncoder()
    y = encoder.fit_transform(clean[TARGET].astype(str))
    X = clean[FEATURES]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    model = build_pipeline(SVC(
        C=10, gamma="scale", probability=True, random_state=RANDOM_STATE
    ))
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision (macro)": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "Recall (macro)": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "F1 (macro)": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }
    defaults = X_train.median(numeric_only=True).to_dict()
    return model, encoder, clean, X_test, y_test, y_pred, metrics, defaults


@st.cache_data
def evaluate_candidates(data, folds):
    clean = data[FEATURES + [TARGET]].copy()
    for col in FEATURES:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    clean[TARGET] = clean[TARGET].astype("string").str.strip()
    clean = clean.dropna(subset=[TARGET]).drop_duplicates().reset_index(drop=True)
    X = clean[FEATURES]
    y = LabelEncoder().fit_transform(clean[TARGET].astype(str))
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy", "f1_macro": "f1_macro",
        "precision_macro": "precision_macro", "recall_macro": "recall_macro"
    }
    rows = []
    candidates = model_candidates()
    progress = st.progress(0, text="Menjalankan cross-validation...")
    status = st.empty()
    for idx, (name, estimator) in enumerate(candidates.items(), start=1):
        status.write(f"Mengevaluasi {name} ({idx}/6)")
        scores = cross_validate(
            build_pipeline(estimator), X_train, y_train,
            cv=cv, scoring=scoring, n_jobs=-1
        )
        rows.append({
            "Model": name,
            "Accuracy": scores["test_accuracy"].mean(),
            "Precision (macro)": scores["test_precision_macro"].mean(),
            "Recall (macro)": scores["test_recall_macro"].mean(),
            "F1 (macro)": scores["test_f1_macro"].mean(),
            "Std F1": scores["test_f1_macro"].std(),
        })
        progress.progress(idx / 6, text=f"Selesai: {name}")
    progress.empty()
    status.empty()
    return pd.DataFrame(rows).sort_values("F1 (macro)", ascending=False).reset_index(drop=True)


# Dataset dan model disiapkan otomatis saat aplikasi dibuka.
dataset, dataset_source = load_dataset()

if dataset is None:
    st.error(
        "Dataset bawaan belum ditemukan. Tambahkan file Dry_Bean_Dataset.xlsx "
        "ke folder data/ pada repository GitHub."
    )
    st.code("dry-bean-streamlit/\\n├── app.py\\n└── data/\\n    └── Dry_Bean_Dataset.xlsx")
    st.stop()

missing_columns = [c for c in FEATURES + [TARGET] if c not in dataset.columns]
if missing_columns:
    st.error("Kolom dataset tidak lengkap: " + ", ".join(missing_columns))
    st.stop()

with st.spinner("Menyiapkan dataset dan model prediksi untuk pertama kali..."):
    model, encoder, train_df, X_test, y_test, y_pred, metrics, feature_defaults = train_default_model(dataset)

with st.sidebar:
    st.title("🫘 Dry Bean ML")
    st.caption("Proyek UAS Big Data dan Machine Learning")
    st.markdown("---")
    st.markdown("**Kelompok 1 — Kelas 5SI-C**")
    st.write("Mutia Anggraini")
    st.write("Farhatun Nahri")
    st.write("Rifqi Mahdhika Rindani")
    st.markdown("---")
    st.caption(f"Dataset: {len(train_df):,} sampel • 16 fitur • 7 kelas")
    st.caption("Algoritma utama: SVM RBF")
    st.success("Dataset dan model siap digunakan.")

tab_home, tab_eda, tab_train, tab_single, tab_batch, tab_info = st.tabs([
    "🏠 Dashboard", "📊 Eksplorasi Data", "🧠 Pelatihan & Evaluasi",
    "🔎 Prediksi Satu Data", "📁 Prediksi Banyak Data", "ℹ️ Tentang Model"
])

with tab_home:
    st.subheader("Dashboard proyek")
    st.write(
        "Aplikasi ini mengidentifikasi varietas kacang kering berdasarkan karakteristik "
        "geometri hasil pengukuran citra. Terdapat tujuh kelas: SEKER, BARBUNYA, "
        "BOMBAY, CALI, DERMASON, HOROZ, dan SIRA."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah sampel", f"{len(train_df):,}")
    c2.metric("Fitur geometri", "16")
    c3.metric("Jenis kacang", f"{train_df[TARGET].nunique()} kelas")
    c4.metric("Algoritma pembanding", "6")
    st.success("Dataset sudah tersedia otomatis. Pengunjung tidak perlu mengunggah dataset.")
    st.markdown("#### Hasil evaluasi awal model SVM RBF")
    cols = st.columns(4)
    for col, (label, value) in zip(cols, metrics.items()):
        col.metric(label, f"{value:.2%}")
    st.markdown("#### Alur penggunaan")
    st.markdown(
        "1. Buka **Eksplorasi Data** untuk melihat dataset dan grafik.\n"
        "2. Buka **Pelatihan & Evaluasi** untuk melihat perbandingan enam algoritma.\n"
        "3. Gunakan **Prediksi Satu Data** untuk memasukkan 16 fitur secara manual.\n"
        "4. Gunakan **Prediksi Banyak Data** untuk mencoba dataset contoh atau mengunggah file sendiri."
    )

with tab_eda:
    st.subheader("Eksplorasi data (EDA)")
    st.caption(f"Dataset dimuat otomatis dari: {dataset_source}")
    e1, e2, e3 = st.columns(3)
    e1.metric("Jumlah baris", f"{len(train_df):,}")
    e2.metric("Jumlah kolom", len(train_df.columns))
    e3.metric("Duplikasi", f"{train_df.duplicated().sum():,}")
    st.markdown("**Pratinjau dataset**")
    st.dataframe(train_df.head(20), use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.markdown("**Distribusi varietas kacang**")
        counts = train_df[TARGET].value_counts()
        fig, ax = plt.subplots(figsize=(8, 4))
        counts.plot(kind="bar", ax=ax, color="#168b80")
        ax.set_ylabel("Jumlah sampel")
        ax.set_xlabel("Kelas")
        ax.tick_params(axis="x", rotation=35)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("**Persentase kelas**")
        st.dataframe(
            (train_df[TARGET].value_counts(normalize=True) * 100)
            .round(2).rename("Persentase (%)"),
            use_container_width=True
        )
    st.markdown("**Statistik deskriptif fitur**")
    st.dataframe(train_df[FEATURES].describe().T, use_container_width=True)
    st.markdown("**Korelasi antar fitur**")
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(train_df[FEATURES].corr(numeric_only=True), cmap="coolwarm", center=0, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

with tab_train:
    st.subheader("Pelatihan dan evaluasi model")
    st.write(
        "Dataset pelatihan sudah disediakan oleh aplikasi. Tekan tombol di bawah "
        "untuk membandingkan enam algoritma menggunakan stratified cross-validation."
    )
    cv_folds = st.selectbox("Jumlah fold cross-validation", [3, 5], index=1)
    if st.button("🚀 Jalankan evaluasi enam algoritma", type="primary"):
        try:
            with st.spinner("Evaluasi model sedang berjalan. Proses ini mungkin membutuhkan waktu..."):
                cv_df = evaluate_candidates(train_df, cv_folds)
            st.session_state["cv_results"] = cv_df
        except Exception as exc:
            st.exception(exc)
    if "cv_results" in st.session_state:
        cv_df = st.session_state["cv_results"]
        st.markdown("#### Hasil perbandingan enam algoritma")
        st.dataframe(
            cv_df.style.format({
                c: "{:.4f}" for c in cv_df.columns if c != "Model"
            }),
            use_container_width=True
        )
        fig, ax = plt.subplots(figsize=(9, 4))
        plot = cv_df.sort_values("F1 (macro)")
        ax.barh(plot["Model"], plot["F1 (macro)"], color="#168b80")
        ax.set_xlim(0, 1)
        ax.set_xlabel("F1 macro")
        ax.set_title("Perbandingan F1 Macro")
        st.pyplot(fig)
        plt.close(fig)
    st.markdown("#### Evaluasi model utama pada data test")
    cols = st.columns(4)
    for col, (label, value) in zip(cols, metrics.items()):
        col.metric(label, f"{value:.2%}")
    left, right = st.columns(2)
    with left:
        st.markdown("**Classification report**")
        report = classification_report(
            y_test, y_pred, target_names=encoder.classes_,
            output_dict=True, zero_division=0
        )
        st.dataframe(pd.DataFrame(report).T.round(4), use_container_width=True)
    with right:
        st.markdown("**Confusion matrix**")
        fig, ax = plt.subplots(figsize=(7, 5))
        ConfusionMatrixDisplay(
            confusion_matrix(y_test, y_pred),
            display_labels=encoder.classes_
        ).plot(ax=ax, xticks_rotation=45, colorbar=False)
        st.pyplot(fig)
        plt.close(fig)

with tab_single:
    st.subheader("Prediksi satu data")
    st.write("Masukkan nilai 16 fitur geometri. Nilai awal menggunakan median data pelatihan.")
    with st.form("single_prediction"):
        cols = st.columns(4)
        values = {}
        for i, feature in enumerate(FEATURES):
            with cols[i % 4]:
                values[feature] = st.number_input(
                    feature, value=float(feature_defaults.get(feature, 0)),
                    format="%.6f", key=f"single_{feature}"
                )
        submitted = st.form_submit_button(
            "🔍 Prediksi jenis kacang", type="primary", use_container_width=True
        )
    if submitted:
        sample = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
        pred = int(model.predict(sample)[0])
        label = encoder.classes_[pred]
        st.success(f"Hasil prediksi: **{label}**")
        probs = model.predict_proba(sample)[0]
        prob_df = pd.DataFrame({
            "Jenis kacang": encoder.classes_, "Probabilitas": probs
        }).sort_values("Probabilitas", ascending=False)
        st.markdown("**Probabilitas setiap kelas**")
        st.dataframe(
            prob_df.style.format({"Probabilitas": "{:.2%}"}),
            use_container_width=True
        )
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.barh(prob_df["Jenis kacang"], prob_df["Probabilitas"], color="#168b80")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Probabilitas")
        st.pyplot(fig)
        plt.close(fig)

with tab_batch:
    st.subheader("Prediksi banyak data sekaligus")
    st.write(
        "Kamu bisa mencoba data contoh yang sudah tersedia atau mengunggah file CSV/XLSX "
        "berisi 16 fitur. Kolom Class tidak wajib disertakan."
    )
    batch_choice = st.radio(
        "Sumber data prediksi",
        ["Gunakan dataset contoh bawaan", "Unggah file sendiri"],
        horizontal=True
    )
    batch = None
    if batch_choice == "Gunakan dataset contoh bawaan":
        sample_size = st.slider(
            "Jumlah baris contoh yang akan diprediksi",
            min_value=10, max_value=min(1000, len(train_df)),
            value=min(100, len(train_df)), step=10
        )
        batch = train_df[FEATURES].head(sample_size).copy()
    else:
        batch_file = st.file_uploader(
            "Pilih file CSV atau XLSX untuk diprediksi",
            type=["csv", "xlsx"], key="batch_upload"
        )
        if batch_file is not None:
            try:
                batch = read_uploaded_table(batch_file)
            except Exception as exc:
                st.error(f"File tidak dapat dibaca: {exc}")
    if batch is not None:
        missing = [c for c in FEATURES if c not in batch.columns]
        if missing:
            st.error("Kolom fitur berikut tidak ditemukan: " + ", ".join(missing))
        else:
            Xb = batch[FEATURES].apply(pd.to_numeric, errors="coerce")
            preds = model.predict(Xb)
            result = batch.copy()
            result["Hasil_Prediksi"] = [
                str(encoder.classes_[int(p)]) for p in preds
            ]
            result["Keyakinan_Model"] = model.predict_proba(Xb).max(axis=1)
            st.success(f"Berhasil memprediksi {len(result):,} baris data.")
            st.dataframe(result, use_container_width=True, height=420)
            csv = result.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "⬇️ Unduh hasil prediksi CSV", data=csv,
                file_name="hasil_prediksi_dry_bean.csv", mime="text/csv",
                use_container_width=True
            )
            out = io.BytesIO()
            with pd.ExcelWriter(out, engine="openpyxl") as writer:
                result.to_excel(writer, index=False, sheet_name="Hasil Prediksi")
            st.download_button(
                "⬇️ Unduh hasil prediksi Excel", data=out.getvalue(),
                file_name="hasil_prediksi_dry_bean.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )

with tab_info:
    st.subheader("Informasi model dan dataset")
    st.markdown("**Tujuan:** klasifikasi multikelas tujuh varietas kacang kering berdasarkan 16 fitur geometri.")
    st.markdown("**Algoritma pembanding:** Logistic Regression, KNN, Decision Tree, Random Forest, SVM (RBF), dan Histogram Gradient Boosting.")
    st.markdown("**Preprocessing:** imputasi nilai kosong menggunakan median dan standardisasi fitur dalam Pipeline.")
    st.markdown("**Model utama:** Support Vector Machine kernel RBF, `C=10`, `gamma='scale'`.")
    st.markdown("**Pembagian data:** 80% data latih dan 20% data uji secara stratified.")
    st.markdown(f"**Dataset:** {len(train_df):,} baris, {len(FEATURES)} fitur, {train_df[TARGET].nunique()} kelas.")
    st.success("Dataset dan model dimuat otomatis ketika aplikasi dibuka.")
    st.caption("Catatan: model dilatih otomatis saat server memulai sesi aplikasi. Cache membantu menghindari pelatihan ulang pada setiap interaksi.")

st.markdown("---")
st.caption("Proyek UAS Big Data dan Machine Learning • Klasifikasi Jenis Kacang Dry Bean • Kelompok 1")
