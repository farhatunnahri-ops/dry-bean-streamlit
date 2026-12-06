from pathlib import Path
import io
import warnings
warnings.filterwarnings("ignore")

import numpy as np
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
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.inspection import permutation_importance

st.set_page_config(page_title="Dry Bean | Klasifikasi ML", page_icon="🫘", layout="wide")

FEATURES = ["Area", "Perimeter", "MajorAxisLength", "MinorAxisLength", "AspectRation",
            "Eccentricity", "ConvexArea", "EquivDiameter", "Extent", "Solidity",
            "roundness", "Compactness", "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4"]
TARGET = "Class"
RANDOM_STATE = 42
CLASS_COLORS = ["#2563eb", "#0f766e", "#d97706", "#7c3aed", "#db2777", "#0891b2", "#65a30d"]

st.markdown("""
<style>
:root { color-scheme: light; }
.block-container {padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1450px;}
.hero {padding: 1.5rem 1.7rem; border-radius: 18px; background: linear-gradient(120deg,#102a43,#176b63); color:white; margin-bottom:1.2rem;}
.hero h1 {color:white; margin:0; font-size:2.15rem;}
.hero p {color:#d9f4ef; margin:.45rem 0 0 0;}
.small-note {color:#64748b; font-size:.9rem;}
[data-testid="stMetric"] {background:#f8fafc; border:1px solid #e2e8f0; padding:12px 14px; border-radius:12px;}
</style>
<div class="hero"><h1>🫘 Prediksi Jenis Kacang Dry Bean</h1><p>Sistem klasifikasi multikelas menggunakan Machine Learning berdasarkan 16 fitur geometri biji kacang.</p></div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("🫘 Dry Bean ML")
    st.caption("Proyek UAS Big Data dan Machine Learning")
    st.markdown("---")
    st.markdown("**Kelompok 1 — Kelas 5SI-C**")
    st.write("Mutia Anggraini")
    st.write("Farhatun Nahri")
    st.write("Rifqi Mahdhika Rindani")
    st.markdown("---")
    st.caption("Dataset: 13.611 sampel • 16 fitur • 7 kelas")
    st.caption("Algoritma utama: SVM RBF")

# Session state holds model and training data for the current running session.
for key, value in {"trained": False, "model": None, "class_names": None, "feature_defaults": None,
                   "train_df": None, "test_df": None, "y_test": None, "y_pred": None,
                   "cv_results": None, "metrics": None, "best_name": None}.items():
    if key not in st.session_state:
        st.session_state[key] = value


def read_table(file):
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
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "SVM (RBF)": SVC(C=10, gamma="scale", probability=True, random_state=RANDOM_STATE),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    }


tab_home, tab_eda, tab_train, tab_single, tab_batch, tab_info = st.tabs([
    "🏠 Dashboard", "📊 Eksplorasi Data", "🧠 Pelatihan & Evaluasi", "🔎 Prediksi Satu Data",
    "📁 Prediksi Banyak Data", "ℹ️ Tentang Model"
])

with tab_home:
    st.subheader("Dashboard proyek")
    st.write("Aplikasi ini mengidentifikasi varietas kacang kering berdasarkan karakteristik geometri hasil pengukuran citra. Terdapat tujuh kelas: SEKER, BARBUNYA, BOMBAY, CALI, DERMASON, HOROZ, dan SIRA.")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Jumlah sampel", "13.611")
    c2.metric("Fitur geometri", "16")
    c3.metric("Jenis kacang", "7 kelas")
    c4.metric("Algoritma pembanding", "6")
    st.markdown("#### Alur penggunaan")
    st.markdown("1. Buka **Pelatihan & Evaluasi** dan unggah dataset berlabel yang memiliki kolom `Class`.\n2. Jalankan pelatihan model. Aplikasi membandingkan enam algoritma menggunakan stratified cross-validation.\n3. Gunakan **Prediksi Satu Data** untuk memasukkan fitur secara manual atau **Prediksi Banyak Data** untuk mengunggah file tanpa label.\n4. Unduh hasil prediksi dalam format CSV.")
    st.info("Untuk menjaga kompatibilitas saat aplikasi dijalankan di server publik, model dilatih langsung di aplikasi dari dataset berlabel. Tidak perlu memuat file model Joblib dari versi scikit-learn yang berbeda.")

with tab_eda:
    st.subheader("Eksplorasi data (EDA)")
    eda_file = st.file_uploader("Unggah dataset Dry Bean berlabel (CSV/XLSX)", type=["csv","xlsx"], key="eda_upload")
    eda_df = None
    if eda_file:
        try:
            eda_df = read_table(eda_file)
            if TARGET not in eda_df.columns:
                st.error("Dataset EDA harus memiliki kolom Class.")
                eda_df = None
        except Exception as e:
            st.error(f"File tidak dapat dibaca: {e}")
    elif st.session_state.train_df is not None:
        eda_df = st.session_state.train_df
        st.caption("Menampilkan dataset yang sudah digunakan pada pelatihan.")
    if eda_df is not None:
        e1,e2,e3 = st.columns(3)
        e1.metric("Jumlah baris", f"{len(eda_df):,}")
        e2.metric("Jumlah kolom", len(eda_df.columns))
        e3.metric("Duplikasi", f"{eda_df.duplicated().sum():,}")
        st.markdown("**Pratinjau dataset**")
        st.dataframe(eda_df.head(20), use_container_width=True)
        if TARGET in eda_df:
            left,right = st.columns(2)
            with left:
                st.markdown("**Distribusi varietas kacang**")
                counts = eda_df[TARGET].value_counts()
                fig,ax = plt.subplots(figsize=(8,4))
                counts.plot(kind="bar", ax=ax, color="#168b80")
                ax.set_ylabel("Jumlah sampel"); ax.set_xlabel("Kelas"); ax.tick_params(axis="x", rotation=35)
                st.pyplot(fig); plt.close(fig)
            with right:
                st.markdown("**Persentase kelas**")
                st.dataframe((eda_df[TARGET].value_counts(normalize=True)*100).round(2).rename("Persentase (%)"), use_container_width=True)
        valid_features = [f for f in FEATURES if f in eda_df.columns]
        if valid_features:
            st.markdown("**Statistik deskriptif fitur**")
            st.dataframe(eda_df[valid_features].describe().T, use_container_width=True)
            st.markdown("**Korelasi antar fitur**")
            fig,ax = plt.subplots(figsize=(12,8))
            sns.heatmap(eda_df[valid_features].corr(numeric_only=True), cmap="coolwarm", center=0, ax=ax)
            st.pyplot(fig); plt.close(fig)
    else:
        st.warning("Unggah dataset berlabel pada bagian ini atau latih model terlebih dahulu agar grafik EDA dapat ditampilkan.")

with tab_train:
    st.subheader("Pelatihan dan evaluasi model")
    st.write("Gunakan dataset pelatihan yang berisi 16 kolom fitur dan satu kolom target `Class`.")
    train_file = st.file_uploader("Pilih dataset pelatihan CSV atau XLSX", type=["csv","xlsx"], key="train_upload")
    cv_folds = st.selectbox("Jumlah fold cross-validation", [3,5], index=1)
    run_training = st.button("🚀 Mulai pelatihan dan evaluasi", type="primary", use_container_width=True)
    if run_training:
        if train_file is None:
            st.error("Silakan unggah dataset pelatihan terlebih dahulu.")
        else:
            try:
                raw = read_table(train_file)
                missing = [c for c in FEATURES+[TARGET] if c not in raw.columns]
                if missing:
                    st.error("Kolom wajib tidak ditemukan: " + ", ".join(missing))
                else:
                    data = raw[FEATURES+[TARGET]].copy()
                    for col in FEATURES:
                        data[col] = pd.to_numeric(data[col], errors="coerce")
                    data[TARGET] = data[TARGET].astype("string").str.strip()
                    data = data.dropna(subset=[TARGET])
                    data = data.drop_duplicates().reset_index(drop=True)
                    counts = data[TARGET].value_counts()
                    if len(counts) < 2 or counts.min() < cv_folds:
                        st.error(f"Data harus memiliki minimal 2 kelas dan setiap kelas minimal {cv_folds} baris.")
                    else:
                        X = data[FEATURES]
                        encoder = LabelEncoder()
                        y = encoder.fit_transform(data[TARGET].astype(str))
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
                        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
                        scoring = {"accuracy":"accuracy", "f1_macro":"f1_macro",
                                   "precision_macro":"precision_macro", "recall_macro":"recall_macro"}
                        candidates = model_candidates()
                        rows=[]
                        progress = st.progress(0, text="Menjalankan cross-validation...")
                        status = st.empty()
                        for idx,(name, estimator) in enumerate(candidates.items(), start=1):
                            status.write(f"Mengevaluasi {name} ({idx}/6)")
                            scores = cross_validate(build_pipeline(estimator), X_train, y_train,
                                                    cv=cv, scoring=scoring, n_jobs=-1)
                            rows.append({"Model":name, "Accuracy":scores["test_accuracy"].mean(),
                                         "Precision (macro)":scores["test_precision_macro"].mean(),
                                         "Recall (macro)":scores["test_recall_macro"].mean(),
                                         "F1 (macro)":scores["test_f1_macro"].mean(),
                                         "Std F1":scores["test_f1_macro"].std()})
                            progress.progress(idx/6, text=f"Selesai: {name}")
                        cv_df = pd.DataFrame(rows).sort_values("F1 (macro)", ascending=False).reset_index(drop=True)
                        # The notebook's selected final model is SVM RBF with C=10 and gamma=scale.
                        # Keep the notebook's chosen algorithm as the primary model for reproducibility.
                        final_name = "SVM (RBF)"
                        final_model = build_pipeline(candidates[final_name])
                        final_model.fit(X_train, y_train)
                        pred = final_model.predict(X_test)
                        metrics = {"Accuracy":accuracy_score(y_test,pred),
                                   "Precision (macro)":precision_score(y_test,pred,average="macro",zero_division=0),
                                   "Recall (macro)":recall_score(y_test,pred,average="macro",zero_division=0),
                                   "F1 (macro)":f1_score(y_test,pred,average="macro",zero_division=0)}
                        st.session_state.update({"trained":True,"model":final_model,"class_names":encoder.classes_,
                            "feature_defaults":X_train.median(numeric_only=True).to_dict(),"train_df":data,
                            "test_df":X_test,"y_test":y_test,"y_pred":pred,"cv_results":cv_df,
                            "metrics":metrics,"best_name":final_name,"encoder":encoder})
                        progress.empty(); status.empty()
                        st.success("Pelatihan selesai. Model SVM RBF siap digunakan untuk prediksi.")
            except Exception as e:
                st.exception(e)
    if st.session_state.trained:
        st.markdown("---")
        st.markdown("#### Hasil perbandingan 6 algoritma (Stratified Cross-Validation)")
        st.dataframe(st.session_state.cv_results.style.format({c:"{:.4f}" for c in st.session_state.cv_results.columns if c!="Model"}), use_container_width=True)
        fig,ax=plt.subplots(figsize=(9,4))
        plot=st.session_state.cv_results.sort_values("F1 (macro)")
        ax.barh(plot["Model"],plot["F1 (macro)"],color="#168b80")
        ax.set_xlim(0,1); ax.set_xlabel("F1 macro"); ax.set_title("Perbandingan F1 Macro")
        st.pyplot(fig); plt.close(fig)
        st.markdown("#### Evaluasi model utama pada data test")
        m=st.session_state.metrics
        cols=st.columns(4)
        for col,(label,val) in zip(cols,m.items()): col.metric(label,f"{val:.2%}")
        st.caption("Model utama mengikuti notebook: SVM RBF, C=10, gamma=scale. Hasil angka dihitung ulang dari dataset yang diunggah.")
        ytest=st.session_state.y_test; ypred=st.session_state.y_pred; names=st.session_state.class_names
        left,right=st.columns([1,1])
        with left:
            st.markdown("**Classification report**")
            rep=classification_report(ytest,ypred,target_names=names,output_dict=True,zero_division=0)
            st.dataframe(pd.DataFrame(rep).T.round(4),use_container_width=True)
        with right:
            st.markdown("**Confusion matrix**")
            fig,ax=plt.subplots(figsize=(7,5))
            ConfusionMatrixDisplay(confusion_matrix(ytest,ypred),display_labels=names).plot(ax=ax,xticks_rotation=45,colorbar=False)
            st.pyplot(fig); plt.close(fig)

with tab_single:
    st.subheader("Prediksi satu data")
    if not st.session_state.trained:
        st.warning("Latih model terlebih dahulu pada tab Pelatihan & Evaluasi.")
    else:
        st.write("Masukkan nilai 16 fitur geometri. Nilai awal menggunakan median data pelatihan.")
        defaults=st.session_state.feature_defaults
        with st.form("single_prediction"):
            cols=st.columns(4); values={}
            for i,feature in enumerate(FEATURES):
                with cols[i%4]:
                    values[feature]=st.number_input(feature,value=float(defaults.get(feature,0)),format="%.6f",key=f"single_{feature}")
            submitted=st.form_submit_button("🔍 Prediksi jenis kacang",type="primary",use_container_width=True)
        if submitted:
            sample=pd.DataFrame([[values[f] for f in FEATURES]],columns=FEATURES)
            model=st.session_state.model
            pred=int(model.predict(sample)[0]); label=st.session_state.class_names[pred]
            st.success(f"Hasil prediksi: **{label}**")
            if hasattr(model,"predict_proba"):
                probs=model.predict_proba(sample)[0]
                prob_df=pd.DataFrame({"Jenis kacang":st.session_state.class_names,"Probabilitas":probs}).sort_values("Probabilitas",ascending=False)
                st.markdown("**Probabilitas setiap kelas**")
                st.dataframe(prob_df.style.format({"Probabilitas":"{:.2%}"}),use_container_width=True)
                fig,ax=plt.subplots(figsize=(8,3.5)); ax.barh(prob_df["Jenis kacang"],prob_df["Probabilitas"],color="#168b80")
                ax.set_xlim(0,1); ax.set_xlabel("Probabilitas"); st.pyplot(fig); plt.close(fig)

with tab_batch:
    st.subheader("Prediksi banyak data sekaligus")
    st.write("Unggah file CSV/XLSX berisi 16 fitur yang sama dengan dataset pelatihan. Kolom `Class` tidak wajib disertakan.")
    if not st.session_state.trained:
        st.warning("Latih model terlebih dahulu pada tab Pelatihan & Evaluasi.")
    else:
        batch_file=st.file_uploader("Pilih file CSV atau XLSX untuk diprediksi",type=["csv","xlsx"],key="batch_upload")
        if batch_file:
            try:
                batch=read_table(batch_file)
                missing=[c for c in FEATURES if c not in batch.columns]
                if missing:
                    st.error("Kolom fitur berikut tidak ditemukan: "+", ".join(missing))
                else:
                    Xb=batch[FEATURES].apply(pd.to_numeric,errors="coerce")
                    preds=st.session_state.model.predict(Xb)
                    result=batch.copy()
                    result["Hasil_Prediksi"]=[str(st.session_state.class_names[int(p)]) for p in preds]
                    if hasattr(st.session_state.model,"predict_proba"):
                        result["Keyakinan_Model"] = st.session_state.model.predict_proba(Xb).max(axis=1)
                    st.success(f"Berhasil memprediksi {len(result):,} baris data.")
                    st.dataframe(result,use_container_width=True,height=420)
                    csv=result.to_csv(index=False).encode("utf-8-sig")
                    st.download_button("⬇️ Unduh hasil prediksi CSV",data=csv,file_name="hasil_prediksi_dry_bean.csv",mime="text/csv",use_container_width=True)
                    out=io.BytesIO()
                    with pd.ExcelWriter(out,engine="openpyxl") as writer: result.to_excel(writer,index=False,sheet_name="Hasil Prediksi")
                    st.download_button("⬇️ Unduh hasil prediksi Excel",data=out.getvalue(),file_name="hasil_prediksi_dry_bean.xlsx",mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",use_container_width=True)
            except Exception as e:
                st.error(f"File tidak dapat diproses: {e}")

with tab_info:
    st.subheader("Informasi model dan dataset")
    st.markdown("**Tujuan:** klasifikasi multikelas tujuh varietas kacang kering berdasarkan 16 fitur geometri.")
    st.markdown("**Algoritma yang dibandingkan:** Logistic Regression, KNN, Decision Tree, Random Forest, SVM (RBF), dan Histogram Gradient Boosting.")
    st.markdown("**Preprocessing:** imputasi nilai kosong menggunakan median dan standardisasi fitur dalam Pipeline untuk mencegah data leakage.")
    st.markdown("**Model utama:** Support Vector Machine kernel RBF, `C=10`, `gamma='scale'`.")
    st.markdown("**Pembagian data:** 80% data latih dan 20% data uji secara stratified; cross-validation dilakukan pada data latih.")
    st.markdown("**Sumber metodologi:** notebook UAS Big Data dan Machine Learning — Klasifikasi Dry Bean, Kelompok 1, kelas 5SI-C.")
    if st.session_state.trained:
        st.success("Model sudah dilatih pada sesi aplikasi ini.")
        st.json({"model":st.session_state.best_name,"parameter":{"C":10,"gamma":"scale","kernel":"rbf"},"metrik_test":st.session_state.metrics})
    else:
        st.info("Belum ada model aktif. Unggah dataset berlabel dan jalankan pelatihan pada tab Pelatihan & Evaluasi.")
    st.caption("Catatan: model yang dilatih melalui aplikasi publik tersimpan selama sesi server aktif. Untuk menghindari kehilangan model setelah server dihentikan, simpan model hasil pelatihan sebagai artefak permanen atau gunakan penyimpanan eksternal.")

st.markdown("---")
st.markdown("<div class='small-note'>Proyek UAS Big Data dan Machine Learning • Klasifikasi Jenis Kacang Dry Bean • Kelompok 1</div>",unsafe_allow_html=True)
