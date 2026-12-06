# Prediksi Jenis Kacang Dry Bean — Streamlit

Aplikasi klasifikasi multikelas berdasarkan notebook UAS Big Data dan Machine Learning.

## Fitur
- Dashboard proyek
- EDA (distribusi kelas, statistik deskriptif, korelasi)
- Pelatihan dan perbandingan 6 algoritma dengan stratified cross-validation
- Evaluasi SVM RBF pada data uji (accuracy, precision, recall, F1, classification report, confusion matrix)
- Prediksi satu sampel dari 16 fitur
- Prediksi batch CSV/XLSX dan unduh hasil CSV/XLSX

## Menjalankan lokal
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Unggah isi folder ini ke GitHub, misalnya pada folder `Streamlit_Dry_Bean_Starter/`.
2. Pilih repository dan branch yang benar.
3. Pada **Main file path**, isi `Streamlit_Dry_Bean_Starter/app.py` (atau `app.py` jika file berada di root).
4. Klik Deploy.
5. Buka aplikasi, masuk tab **Pelatihan & Evaluasi**, lalu unggah `Dry_Bean_Dataset.xlsx` yang memiliki kolom `Class`.
6. Setelah pelatihan selesai, gunakan tab prediksi.

## Catatan penting
Aplikasi melatih model saat runtime dari dataset berlabel. Cara ini sengaja menghindari masalah kompatibilitas artefak Joblib/scikit-learn, termasuk error `SimpleImputer` `_fill_dtype`. Dataset berlabel perlu diunggah ulang jika sesi server baru dimulai atau aplikasi mengalami restart. Untuk penggunaan publik yang stabil tanpa unggah ulang, simpan model final dengan versi scikit-learn yang sama atau gunakan penyimpanan model persisten.
