# Telco Customer Churn Prediction

Proyek prediksi pelanggan yang berpotensi churn menggunakan dataset Telco Customer Churn.

## Latar Belakang

Perusahaan telekomunikasi menghadapi tantangan besar berupa *customer churn* (pelanggan yang berhenti berlangganan). Mendapatkan pelanggan baru jauh lebih mahal dibandingkan mempertahankan pelanggan lama. Oleh karena itu, perusahaan membutuhkan model prediktif untuk mengidentifikasi pelanggan yang berisiko tinggi *churn* lebih awal, sehingga tim retensi dapat memberikan penawaran khusus (seperti diskon atau peningkatan layanan) sebelum mereka benar-benar pergi.

Fokus utama proyek ini bukan sekadar mengejar akurasi tertinggi, melainkan memaksimalkan **Recall** pada kelas *churn*, karena kerugian akibat kehilangan pelanggan (*False Negative*) jauh lebih besar dibandingkan biaya memberikan diskon kepada pelanggan setia (*False Positive*).

## Dataset

Dataset yang digunakan adalah **Telco Customer Churn** yang bersumber dari [Kaggle](https://www.kaggle.com/datasets/hassanraoof/telcocustomerchurn).

- **Jumlah data:** 7.043 baris, 21 kolom.
- **Target:** `Churn` (Yes/No).
- **Distribusi kelas:** Tidak seimbang (5.174 pelanggan tidak churn vs 1.869 pelanggan churn, rasio ~73.5% : 26.5%).
- **Penanganan data:** Kolom `customerID` dihapus karena hanya berupa identitas unik. Kolom `TotalCharges` yang awalnya bertipe teks dan memiliki 11 nilai kosong/spasi dikonversi menjadi numerik dan diisi dengan nilai 0 (karena pelanggan baru dengan `tenure=0` belum memiliki tagihan).

## Pendekatan

1. **Preprocessing & Pipeline:** Menggunakan `ColumnTransformer` dan `Pipeline` dari `scikit-learn` agar proses imputasi, *scaling* (`StandardScaler` untuk fitur numerik), dan *one-hot encoding* untuk fitur kategorikal berjalan otomatis tanpa *data leakage*.
2. **Penanganan Imbalance:** Menggunakan parameter `class_weight="balanced"` pada model untuk memaksa model lebih peduli pada kelas minoritas (`Churn=Yes`).
3. **Pemodelan:** Membandingkan dua algoritma klasifikasi:
   - Logistic Regression (model linear baseline yang cepat dan *interpretable*)
   - Support Vector Machine (SVM dengan kernel RBF)
4. **Evaluasi:** Menggunakan `classification_report`, `confusion_matrix`, dan **5-Fold Cross-Validation** dengan metrik utama **Recall** untuk memastikan performa model stabil dan tidak kebetulan.

## Hasil
| Model | Recall (Churn) | Precision (Churn) | F1 (Churn) | CV Recall (mean) |
|---|---|---|---|---|
| Logistic Regression | 0.78 | 0.50 | 0.61 | 0.80 |
| SVM (RBF) | 0.77 | 0.51 | 0.62 | 0.78 |

![Confusion Matrix Logistic Regression](assets/confusion_matrix_logreg.png)
![Confusion Matrix SVM](assets/confusion_matrix_svm.png)

**Kesimpulan:** Logistic Regression dipilih karena recall lebih tinggi dan stabil di cross-validation, serta lebih cepat dilatih. Dengan `class_weight="balanced"`, model menangkap 78% pelanggan churn (293 dari 374), dengan konsekuensi precision turun ke 0.50 (288 false positive). Trade-off ini dapat diterima jika biaya diskon retensi lebih murah daripada kehilangan pelanggan.

## Cara menjalankan
```bash
pip install -r requirements.txt
python src/train.py
```