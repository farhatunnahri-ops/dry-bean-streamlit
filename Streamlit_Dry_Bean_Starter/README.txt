PANDUAN STREAMLIT - KLASIFIKASI DRY BEAN

ISI FOLDER
- app.py: aplikasi Streamlit
- requirements.txt: daftar library
- dry_bean_model.joblib: dibuat dari notebook setelah model selesai dilatih
- README.txt: panduan ini

LANGKAH 1 - SIMPAN MODEL DARI NOTEBOOK
Jalankan semua cell notebook sampai bagian evaluasi dan kesimpulan.
Tambahkan dan jalankan kode berikut di cell paling bawah:

import joblib

model_data = {
    "model": best_model,
    "class_names": class_names.tolist(),
    "feature_names": X.columns.tolist(),
    "defaults": X.median().to_dict()
}
joblib.dump(model_data, "dry_bean_model.joblib")

Unduh dry_bean_model.joblib dari Jupyter/Colab.

LANGKAH 2 - SIAPKAN FOLDER
Letakkan app.py, requirements.txt, dan dry_bean_model.joblib dalam satu folder.

LANGKAH 3 - JALANKAN DI KOMPUTER
Buka CMD/Terminal pada folder tersebut, lalu jalankan:

py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py

Jika perintah py tidak tersedia, gunakan python sebagai penggantinya.
Aplikasi lokal akan terbuka di browser pada alamat localhost yang ditampilkan terminal.

LANGKAH 4 - AGAR BISA DIBUKA DARI HP
1. Buat akun GitHub dan login.
2. Buat repository baru, misalnya dry-bean-streamlit.
3. Upload app.py, requirements.txt, dan dry_bean_model.joblib.
4. Buka https://share.streamlit.io/
5. Hubungkan akun GitHub.
6. Pilih repository, branch main, dan file utama app.py.
7. Klik Deploy.
8. Tunggu sampai Streamlit memberikan alamat publik berakhiran .streamlit.app.
9. Buka alamat tersebut dari HP untuk menguji.

LANGKAH 5 - BUAT QR CODE
Setelah alamat publik Streamlit aktif, buka situs pembuat QR code, misalnya:
https://www.qrcode-monkey.com/

Tempel alamat publik .streamlit.app, buat QR, lalu unduh gambarnya.
Saat QR dipindai dengan kamera HP, tautan aplikasi akan terbuka di browser.

CATATAN PENTING
- Jangan membuat QR dari localhost atau alamat 192.168.x.x jika ingin bisa dibuka dari internet.
- Repository yang berisi model harus dapat diakses oleh Streamlit Cloud.
- Jangan unggah data rahasia atau data pribadi.
- Model SVM dari notebook tidak menyediakan predict_proba secara default; aplikasi menampilkan kelas prediksi tanpa mengarang persentase keyakinan.
- Versi scikit-learn saat deploy sebaiknya sama dengan versi yang digunakan saat menyimpan model. Cek di notebook dengan:
  import sklearn
  print(sklearn.__version__)
  Jika diperlukan, tambahkan versi tepat itu di requirements.txt, misalnya scikit-learn==1.6.1 (sesuaikan hasil cek).
