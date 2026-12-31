# Electrik-Power-Concumption-Predictive-Analytics

## Domain Proyek

Konsumsi listrik rumah tangga merupakan salah satu komponen utama dalam total beban energi nasional. Fluktuasi permintaan daya listrik yang dipengaruhi oleh pola aktivitas harian, hari kerja dibandingkan akhir pekan, serta perubahan musim sering kali menyulitkan pengelolaan beban (*load management*) dan perencanaan biaya energi. Bagi konsumen, ketidaktahuan terhadap pola pemakaian dapat menyebabkan pemborosan dan lonjakan tagihan listrik; sementara bagi penyedia energi, ketidakakuratan estimasi beban meningkatkan risiko ketidakseimbangan pasokan dan permintaan [1].

Dengan tersedianya data pengukuran *smart meter* beresolusi tinggi, pendekatan *predictive analytics* berbasis *machine learning* dapat dimanfaatkan untuk memprediksi konsumsi daya aktif listrik pada periode berikutnya secara otomatis. Permasalahan ini diselesaikan dengan mengolah data historis deret waktu (*time series*) konsumsi listrik menjadi fitur-fitur informatif—seperti pola waktu siklikal, *lag* konsumsi sebelumnya, dan statistik bergerak (*rolling statistics*)—lalu melatih beberapa algoritma regresi untuk memperoleh model dengan tingkat kesalahan prediksi terendah [2].

### Referensi
[1] G. Hebrail and A. Berard, "Individual Household Electric Power Consumption," *UCI Machine Learning Repository*, 2012. [Online]. Available: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

[2] R. J. Hyndman and G. Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed. Melbourne, Australia: OTexts, 2021. [Online]. Available: https://otexts.com/fpp3/

[3] T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed. New York, NY, USA: Springer, 2009.

---

## Business Understanding

### Problem Statements
1. Bagaimana mengolah dan menyiapkan data konsumsi listrik rumah tangga beresolusi per menit (`2.075.259` baris) yang mengandung *missing values* agar siap digunakan untuk pemodelan *time series* tanpa menimbulkan *data leakage*?
2. Fitur apa saja (pola waktu, riwayat konsumsi sebelumnya, dan statistik bergerak) yang berperan penting dalam membentuk pola konsumsi daya aktif listrik per jam?
3. Algoritma regresi manakah yang memberikan performa paling akurat dalam memprediksi konsumsi daya aktif listrik rumah tangga (`Global_active_power`) per jam pada data masa depan yang belum pernah dilihat model?

### Goals
1. Menghasilkan dataset deret waktu per jam yang bersih (bebas *missing values*), terstruktur, dan bebas dari *data leakage* melalui pemisahan data berbasis waktu (*time-based split*).
2. Mengidentifikasi pola konsumsi listrik harian, mingguan, dan bulanan melalui *Exploratory Data Analysis* (EDA) serta mengevaluasi kontribusi fitur (*feature importance*) terhadap prediksi.
3. Membangun, membandingkan, dan memilih model regresi terbaik untuk memprediksi `Global_active_power` (kW) per jam dengan kesalahan prediksi (MAE dan RMSE) serendah mungkin serta nilai koefisien determinasi ($R^2$) setinggi mungkin.

### Solution statements
Untuk mencapai *goals* di atas, diterapkan tiga pendekatan algoritma regresi yang hasilnya diukur secara kuantitatif menggunakan metrik **MAE**, **RMSE**, dan **$R^2$** pada data uji kronologis (20% periode terakhir):

1. **Ridge Regression (Baseline Linear):** Model regresi linear dengan regularisasi L2 yang dipadukan dengan `StandardScaler` di dalam `Pipeline`. Digunakan sebagai *baseline* untuk mengukur seberapa jauh hubungan linear sederhana dapat menjelaskan variasi konsumsi listrik.
2. **Random Forest Regressor (Ensemble Bagging):** Model *ensemble* berbasis banyak pohon keputusan yang dilatih secara paralel untuk menangkap hubungan non-linear serta interaksi antar fitur waktu dan *lag*.
3. **HistGradientBoostingRegressor (Ensemble Gradient Boosting):** Model *boosting* berbasis histogram yang secara bertahap memperbaiki kesalahan prediksi model sebelumnya, sehingga efisien dan akurat pada data tabular berukuran puluhan ribu baris.

Model dengan nilai **RMSE** terendah (serta didukung **MAE** terendah dan **$R^2$** tertinggi) dipilih sebagai solusi terbaik.

---

## Data Understanding

Dataset yang digunakan adalah **Individual Household Electric Power Consumption** (`household_power_consumption.csv`) yang bersumber dari [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption).

- **Ukuran dataset mentah:** `2.075.259` baris × `9` kolom.
- **Rentang waktu:** `16 Desember 2006 17:24:00` hingga `26 November 2010 21:02:00` (interval pencatatan per 1 menit).
- **Kondisi data:** Setiap kolom pengukuran numerik memiliki `25.979` nilai kosong (`1,25%`) yang pada file mentah direpresentasikan dengan karakter `?`.

### Variabel-variabel pada dataset adalah sebagai berikut:
- `Date` : Tanggal pencatatan dalam format `dd/mm/yyyy`.
- `Time` : Waktu pencatatan dalam format `hh:mm:ss`.
- `Global_active_power` : Daya aktif rata-rata per menit rumah tangga (kilowatt / kW). Variabel ini menjadi **target (`y`)** yang diprediksi.
- `Global_reactive_power` : Daya reaktif rata-rata per menit rumah tangga (kilowatt / kW).
- `Voltage` : Tegangan listrik rata-rata per menit (Volt / V).
- `Global_intensity` : Intensitas arus listrik rata-rata per menit (Ampere / A).
- `Sub_metering_1` : Konsumsi energi aktif pada area dapur seperti mesin cuci piring, oven, dan microwave (watt-hour / Wh).
- `Sub_metering_2` : Konsumsi energi aktif pada ruang cuci seperti mesin cuci, pengering, kulkas, dan lampu (watt-hour / Wh).
- `Sub_metering_3` : Konsumsi energi aktif untuk pemanas air listrik dan *air conditioner* (watt-hour / Wh).

### Ringkasan Missing Values (Data Mentah)
| Kolom | Jumlah Missing | Persentase (%) |
| :--- | :---: | :---: |
| `Global_active_power` | 25.979 | 1,25% |
| `Global_reactive_power` | 25.979 | 1,25% |
| `Voltage` | 25.979 | 1,25% |
| `Global_intensity` | 25.979 | 1,25% |
| `Sub_metering_1` | 25.979 | 1,25% |
| `Sub_metering_2` | 25.979 | 1,25% |
| `Sub_metering_3` | 25.979 | 1,25% |

### Ringkasan Statistik Setelah Resampling Per Jam (`34.589` baris)
| Fitur | Mean | Std | Min | Median (50%) | Max |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Global_active_power` (kW) | 1,090 | 0,894 | 0,124 | 0,803 | 6,561 |
| `Global_reactive_power` (kW) | 0,124 | 0,067 | 0,000 | 0,107 | 0,774 |
| `Voltage` (V) | 240,833 | 3,002 | 225,835 | 240,975 | 251,902 |
| `Global_intensity` (A) | 4,622 | 3,744 | 0,503 | 3,423 | 28,383 |
| `Sub_metering_1` (Wh) | 66,566 | 211,103 | 0,000 | 0,000 | 2.902,000 |
| `Sub_metering_2` (Wh) | 77,351 | 250,098 | 0,000 | 20,000 | 2.786,000 |
| `Sub_metering_3` (Wh) | 386,528 | 440,442 | 0,000 | 99,000 | 1.471,470 |

### Exploratory Data Analysis (EDA)
Pada [project.ipynb](project.ipynb), eksplorasi data dilakukan melalui beberapa visualisasi:
1. **Tren Harian & Rata-rata Bergerak 30 Hari:** Memperlihatkan fluktuasi musiman tahunan yang konsisten sepanjang 2006–2010.
2. **Pola Musiman (Per Jam, Hari, dan Bulan):** Menunjukkan perbedaan jelas konsumsi listrik berdasarkan jam aktivitas (puncak pada pagi dan malam hari), variasi antara hari kerja dan akhir pekan, serta kenaikan konsumsi pada bulan-bulan musim dingin.
3. **Distribusi Target:** Histogram `Global_active_power` per jam bersifat miring ke kanan (*right-skewed*), di mana sebagian besar nilai berada di bawah `1,58 kW` (kuartil ke-3).
4. **Heatmap Korelasi:** Memperlihatkan hubungan sangat kuat antara `Global_active_power` dan `Global_intensity` serta korelasi positif dengan `Sub_metering_3` dan korelasi negatif moderat dengan `Voltage`. Temuan ini menegaskan pentingnya menghindari penggunaan variabel listrik pada waktu yang sama (`t`) sebagai fitur agar tidak terjadi *data leakage*.

---

## Data Preparation

Seluruh tahapan *data preparation* berikut dilakukan secara berurutan sesuai dengan alur kode di [project.ipynb](project.ipynb):

1. **Penggabungan Kolom Waktu (`Date` + `Time`) dan Konversi Numerik**
   - Kolom `Date` dan `Time` digabungkan menjadi `DatetimeIndex` dengan format `%d/%m/%Y %H:%M:%S` lalu diurutkan secara kronologis.
   - Seluruh kolom pengukuran dikonversi menjadi tipe numerik (`pd.to_numeric(..., errors="coerce")`) karena adanya karakter `?` pada data mentah.
   - *Alasan:* Diperlukan agar operasi interpolasi waktu, *resampling*, dan perhitungan *lag* berjalan akurat.

2. **Penanganan *Missing Values* dengan Interpolasi Waktu**
   - Sebanyak `25.979` baris kosong (`1,25%`) diisi menggunakan `interpolate(method="time").bfill().ffill()` sehingga tersisa `0` missing values.
   - *Alasan:* Data bersifat deret waktu kontinu sehingga interpolasi berdasarkan jarak waktu lebih realistis dibandingkan menghapus baris atau mengisi dengan rata-rata global.

3. **Resampling dari Per Menit ke Per Jam (`1h`)**
   - Data diagregasikan dari `2.075.259` baris per menit menjadi `34.589` baris per jam menggunakan `mean` untuk daya, tegangan, dan arus, serta `sum` untuk ketiga kolom *sub-metering* (satuan energi Wh).
   - *Alasan:* Mengurangi *noise* fluktuasi menit-ke-menit, mempercepat pelatihan model, dan lebih relevan untuk kebutuhan prediksi konsumsi listrik operasional.

4. **Feature Engineering (Bebas *Data Leakage*)**
   - Dibentuk `24` fitur prediktor untuk memprediksi `Global_active_power` pada jam ke-`t`:
     - **Fitur kalender & siklikal (9 fitur):** `hour`, `dayofweek`, `day`, `month`, `is_weekend`, `hour_sin`, `hour_cos`, `month_sin`, `month_cos`.
     - **Lag target (6 fitur):** `lag_1`, `lag_2`, `lag_3`, `lag_24`, `lag_48`, `lag_168` (1 jam hingga 1 minggu sebelumnya).
     - **Lag fitur listrik lain pada `t-1` (6 fitur):** `Global_reactive_power_lag_1`, `Voltage_lag_1`, `Global_intensity_lag_1`, `Sub_metering_1_lag_1`, `Sub_metering_2_lag_1`, `Sub_metering_3_lag_1`.
     - **Rolling statistics dari `shift(1)` (3 fitur):** `roll_mean_3`, `roll_mean_24`, `roll_std_24`.
   - Baris awal yang memiliki nilai `NaN` akibat proses *shift/lag* dihapus (`dropna()`), menghasilkan `34.421` baris × `25` kolom (`24` fitur + `1` target).
   - *Alasan:* Menangkap pola harian/mingguan dan autokorelasi konsumsi listrik sekaligus mencegah kebocoran informasi masa kini/masa depan (`t`) ke dalam fitur.

   ```python
   # Contoh cuplikan feature engineering dari project.ipynb
   for lag in [1, 2, 3, 24, 48, 168]:
       data[f"lag_{lag}"] = df_hourly["Global_active_power"].shift(lag)

   shifted_target = df_hourly["Global_active_power"].shift(1)
   data["roll_mean_3"] = shifted_target.rolling(3).mean()
   data["roll_mean_24"] = shifted_target.rolling(24).mean()
   data["roll_std_24"] = shifted_target.rolling(24).std()
   ```

5. **Pembagian Data Berbasis Waktu (*Time-Based Split*)**
   - Data dibagi secara kronologis (tanpa pengacakan) dengan proporsi **80% data latih** dan **20% data uji**:
     - **Data Train:** `27.536` baris (`2006-12-23 17:00:00` s.d. `2010-02-13 00:00:00`).
     - **Data Test:** `6.885` baris (`2010-02-13 01:00:00` s.d. `2010-11-26 21:00:00`).
   - *Alasan:* Pada kasus *time series*, pengacakan acak dapat membuat model "mengintip" data masa depan saat pelatihan dan menghasilkan evaluasi yang terlalu optimistis.

6. **Standardisasi Fitur (*Feature Scaling*) pada Pipeline Linear**
   - `StandardScaler` diterapkan khusus pada *pipeline* **Ridge Regression** agar skala setiap fitur seragam sebelum regularisasi L2 bekerja.

---

## Modeling

Pada tahap pemodelan, tiga algoritma regresi dilatih pada `X_train` (`27.536` baris × `24` fitur) dan diuji pada `X_test` (`6.885` baris) dengan pembagian berbasis waktu. Setiap algoritma dibahas dengan urutan: **cara kerja**, **parameter**, dan **kelebihan/kekurangan**. Seluruh parameter yang tidak disebutkan secara eksplisit pada kode menggunakan nilai *default* dari *scikit-learn*.

### 1. Ridge Regression (Baseline Linear)

#### Cara Kerja
Ridge Regression adalah regresi linear yang diberi "rem" berupa regularisasi L2. Model memprediksi target sebagai kombinasi linear dari seluruh fitur:

$$\hat{y} = w_0 + w_1 x_1 + w_2 x_2 + \dots + w_{24} x_{24}$$

Bobot $w$ dicari dengan meminimalkan *loss* berikut:

$$\min_{w} \; \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 \; + \; \alpha \sum_{j=1}^{p} w_j^2$$

Langkah kerjanya:
1. `StandardScaler` mengubah setiap fitur menjadi berskala seragam (rata-rata 0, standar deviasi 1) agar penalti L2 adil terhadap semua fitur, tidak berat sebelah pada fitur berskala besar seperti `Sub_metering_1`.
2. Bobot dihitung secara analitik dengan meminimalkan jumlah kuadrat kesalahan **ditambah** penalti $\alpha \sum w_j^2$.
3. Suku penalti membuat bobot tidak boleh terlalu besar. Analoginya seperti menyuruh semua fitur "berbagi peran" secara merata. Hal ini penting karena fitur *lag* saling berkorelasi tinggi (misalnya `lag_1`, `lag_2`, dan `roll_mean_3`), sehingga tanpa penalti bobotnya bisa meledak dan tidak stabil.

#### Parameter
| Komponen | Parameter | Nilai | Keterangan |
| :--- | :--- | :---: | :--- |
| `StandardScaler` | `with_mean`, `with_std` | `True`, `True` | *Default*. Fitur dipusatkan dan dibagi simpangan baku. |
| `Ridge` | `alpha` | `1.0` | *Default*. Kekuatan regularisasi L2; semakin besar, bobot semakin ditekan menuju 0. |
| `Ridge` | `fit_intercept` | `True` | *Default*. Model menghitung suku konstan $w_0$. |
| `Ridge` | `solver` | `"auto"` | *Default*. *Scikit-learn* memilih penyelesai yang sesuai secara otomatis. |

Tidak ada parameter yang diubah dari nilai *default*, sehingga model ini murni berperan sebagai *baseline*.

#### Kelebihan dan Kekurangan
- **Kelebihan:** Sangat cepat dilatih, mudah diinterpretasi lewat bobot, dan stabil terhadap multikolinearitas antar fitur *lag*.
- **Kekurangan:** Hanya mampu memodelkan hubungan linear sehingga kurang fleksibel menangkap pola non-linear antara jam, musim, dan lonjakan daya.

### 2. Random Forest Regressor (Ensemble Bagging)

#### Cara Kerja
Random Forest adalah kumpulan banyak pohon keputusan yang "dimintai pendapat" lalu dirata-ratakan, seperti meminta 100 analis memperkirakan konsumsi listrik lalu mengambil rata-rata jawabannya. Langkah kerjanya:
1. **Bootstrap sampling:** Untuk setiap pohon, diambil sampel acak dari data latih *dengan pengembalian*, sehingga tiap pohon melihat versi data yang sedikit berbeda.
2. **Membangun pohon keputusan:** Setiap pohon membelah data secara berulang dengan aturan "jika `lag_1` ≤ sekian, ke kiri, jika tidak ke kanan". Pada setiap pembelahan dipilih fitur dan ambang batas yang paling menurunkan *mean squared error* (kriteria `squared_error`). Pembelahan berhenti ketika kedalaman maksimum tercapai atau daun sudah terlalu kecil.
3. **Prediksi daun:** Nilai prediksi pada sebuah daun adalah rata-rata target data latih yang jatuh di daun tersebut.
4. **Agregasi:** Prediksi akhir adalah rata-rata prediksi seluruh pohon. Rata-rata ini menurunkan varians sehingga hasilnya lebih stabil daripada satu pohon tunggal yang mudah *overfitting*.

Pohon-pohon dilatih independen satu sama lain (paralel). Itulah yang disebut *bagging*.

#### Parameter
| Parameter | Nilai | Status | Keterangan |
| :--- | :---: | :---: | :--- |
| `n_estimators` | `100` | *Default* | Jumlah pohon dalam hutan. |
| `max_depth` | `16` | Diubah (*default*: `None`) | Membatasi kedalaman pohon agar tidak menghafal data latih (*overfitting*). |
| `min_samples_leaf` | `4` | Diubah (*default*: `1`) | Setiap daun minimal berisi 4 sampel sehingga prediksi lebih halus dan tidak mengikuti *noise*. |
| `n_jobs` | `-1` | Diubah (*default*: `None`) | Memakai seluruh *core* CPU agar pelatihan paralel lebih cepat; tidak memengaruhi hasil model. |
| `random_state` | `42` | Diubah (*default*: `None`) | Mengunci keacakan agar hasil dapat direproduksi. |
| `criterion` | `squared_error` | *Default* | Ukuran kualitas pembelahan. |
| `max_features` | `1.0` | *Default* | Seluruh fitur dipertimbangkan pada setiap pembelahan. |
| `bootstrap` | `True` | *Default* | Sampel diambil dengan pengembalian untuk tiap pohon. |

#### Kelebihan dan Kekurangan
- **Kelebihan:** Mampu menangkap interaksi non-linear antar fitur, tidak sensitif terhadap skala fitur (tanpa `StandardScaler`), dan menyediakan *feature importance*.
- **Kekurangan:** Lebih lambat dan boros memori dibandingkan model linear, serta cenderung menghasilkan prediksi yang agak "mendatar" pada puncak konsumsi ekstrem karena efek perataan.

### 3. HistGradientBoostingRegressor (Ensemble Gradient Boosting)

#### Cara Kerja
Berbeda dengan Random Forest yang melatih pohon secara paralel, *gradient boosting* melatih pohon **secara berurutan**, di mana setiap pohon baru bertugas memperbaiki kesalahan gabungan pohon-pohon sebelumnya. Analoginya seperti seorang murid yang mengerjakan soal, lalu setiap putaran belajar khusus dari soal yang masih salah. Langkah kerjanya:
1. **Binning histogram:** Setiap fitur numerik dikelompokkan ke dalam maksimal 255 *bin*. Pencarian titik pembelahan menjadi jauh lebih cepat karena hanya memeriksa batas *bin*, bukan setiap nilai unik.
2. **Prediksi awal:** Model dimulai dari tebakan konstan, yaitu rata-rata target data latih ($F_0$).
3. **Hitung residual:** Pada tiap iterasi $m$, dihitung selisih antara nilai aktual dan prediksi saat ini. Pada *loss* `squared_error`, residual ini setara dengan gradien negatif.
4. **Latih pohon kecil:** Sebuah pohon dilatih untuk memprediksi residual tersebut.
5. **Perbarui prediksi:** Hasil pohon ditambahkan dengan bobot kecil:

$$F_m(x) = F_{m-1}(x) + \eta \cdot h_m(x)$$

   dengan $\eta$ adalah `learning_rate` dan $h_m$ adalah pohon pada iterasi ke-$m$.
6. **Ulangi** langkah 3-5 hingga mencapai `max_iter` atau pelatihan berhenti lebih awal (*early stopping*).

#### Parameter
| Parameter | Nilai | Status | Keterangan |
| :--- | :---: | :---: | :--- |
| `max_iter` | `300` | Diubah (*default*: `100`) | Batas maksimum jumlah pohon (iterasi *boosting*). |
| `learning_rate` | `0.05` | Diubah (*default*: `0.1`) | Ukuran langkah koreksi tiap pohon. Nilai kecil lebih halus dan tahan *overfitting*, sehingga butuh iterasi lebih banyak. |
| `max_depth` | `8` | Diubah (*default*: `None`) | Membatasi kedalaman tiap pohon agar tetap "lemah" dan tidak menghafal data. |
| `random_state` | `42` | Diubah (*default*: `None`) | Mengunci keacakan agar hasil dapat direproduksi. |
| `loss` | `squared_error` | *Default* | Fungsi kerugian yang diminimalkan. |
| `max_leaf_nodes` | `31` | *Default* | Jumlah daun maksimum per pohon. |
| `min_samples_leaf` | `20` | *Default* | Jumlah sampel minimum pada tiap daun. |
| `l2_regularization` | `0.0` | *Default* | Tidak ada penalti L2 tambahan pada bobot daun. |
| `max_bins` | `255` | *Default* | Jumlah *bin* maksimum untuk histogram tiap fitur. |
| `early_stopping` | `"auto"` | *Default* | Aktif otomatis jika data latih lebih dari 10.000 baris (di sini `27.536`), sehingga jumlah iterasi sebenarnya bisa kurang dari `max_iter`. Memakai `validation_fraction=0.1` dan `n_iter_no_change=10` (*default*). |

#### Kelebihan dan Kekurangan
- **Kelebihan:** Menggabungkan kecepatan *binning* histogram dengan kekuatan *boosting* yang terus menekan *residual error*, sehingga akurat pada data tabular.
- **Kekurangan:** Memiliki lebih banyak *hyperparameter* yang perlu disetel dan interpretasinya kurang langsung dibandingkan regresi linear.

### Pemilihan Model Terbaik
Berdasarkan hasil pada bagian *Evaluation*, **HistGradientBoostingRegressor** dipilih sebagai model terbaik karena memperoleh **RMSE terendah (`0,4537 kW`)**, **MAE terendah (`0,3121 kW`)**, dan **$R^2$ tertinggi (`0,6117`)**.

---

## Evaluation

### Metrik Evaluasi
Evaluasi dilakukan dengan tiga metrik regresi yang sesuai untuk target numerik kontinu (`Global_active_power` dalam kW):

1. **Mean Absolute Error (MAE)**
   Rata-rata selisih absolut antara nilai aktual ($y_i$) dan prediksi ($\hat{y}_i$), dalam satuan asli (kW). Semakin kecil semakin baik.
   $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$

2. **Root Mean Squared Error (RMSE)**
   Akar dari rata-rata kuadrat kesalahan. Kesalahan besar dihukum lebih berat, sehingga relevan untuk perencanaan beban saat terjadi lonjakan.
   $$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$

3. **Koefisien Determinasi ($R^2$)**
   Proporsi varians target yang berhasil dijelaskan model. Nilai `1` berarti sempurna, `0` setara dengan selalu memprediksi rata-rata.
   $$R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2}$$

### Hasil Evaluasi pada Data Uji (`6.885` baris)
Seluruh model dilatih dengan skema yang sama (80% data latih, 20% data uji kronologis) dan dievaluasi pada data uji yang sama.

| Model | MAE (kW) | RMSE (kW) | R² |
| :--- | :---: | :---: | :---: |
| **HistGradientBoosting** | **0,3121** | **0,4537** | **0,6117** |
| Random Forest | 0,3133 | 0,4588 | 0,6030 |
| Ridge Regression | 0,3556 | 0,5018 | 0,5250 |

### Komparasi Model dan Penentuan Model Terbaik
| Perbandingan | Penurunan RMSE | Penurunan MAE | Kenaikan R² |
| :--- | :---: | :---: | :---: |
| Random Forest vs Ridge | 0,0430 kW (~8,6%) | 0,0423 kW (~11,9%) | +0,0780 |
| HistGradientBoosting vs Ridge | 0,0481 kW (~9,6%) | 0,0435 kW (~12,2%) | +0,0867 |
| HistGradientBoosting vs Random Forest | 0,0051 kW (~1,1%) | 0,0012 kW (~0,4%) | +0,0087 |

- **Model non-linear jauh mengungguli baseline.** Kedua model *ensemble* menurunkan RMSE sekitar 9-10% dan MAE sekitar 12% dibandingkan Ridge. Ini menunjukkan adanya pola non-linear (interaksi jam, hari, dan riwayat konsumsi) yang tidak tertangkap model linear.
- **HistGradientBoosting adalah model terbaik** karena unggul di ketiga metrik. Namun selisihnya terhadap Random Forest sangat tipis (RMSE hanya ~1,1% lebih rendah). Karena evaluasi memakai satu kali pembagian waktu, keunggulan ini perlu dibaca sebagai "sedikit lebih baik", bukan "jauh lebih baik".

### Fitur yang Paling Berpengaruh
*Feature importance* dari Random Forest (lihat grafik "15 Fitur Terpenting" pada notebook) menunjukkan:
1. `Global_intensity_lag_1` mendominasi dengan kontribusi sekitar **53%**, karena arus listrik satu jam sebelumnya hampir berbanding lurus dengan daya aktif.
2. Disusul `lag_1` (~8%) dan `lag_168` (~4,5%), yang menandakan konsumsi jam sebelumnya dan konsumsi pada jam yang sama di minggu sebelumnya sangat informatif.
3. Fitur lain yang masuk 15 besar adalah `Sub_metering_3_lag_1`, fitur jam (`hour_sin`, `hour`, `hour_cos`), `lag_24`, dan `lag_48`. Ini konsisten dengan pola harian dan mingguan pada EDA.

### Dampak Model terhadap Business Understanding

#### Apakah Setiap Problem Statement Terjawab?
| Problem Statement | Status | Penjelasan |
| :--- | :---: | :--- |
| 1. Cara mengolah data per menit yang mengandung *missing values* tanpa *data leakage* | Terjawab | Data dibersihkan dengan interpolasi waktu hingga `0` *missing values*, diagregasi ke per jam (`34.589` baris), seluruh fitur dibangun dari informasi `t-1` ke belakang, dan data dibagi secara kronologis. |
| 2. Fitur yang berperan penting dalam pola konsumsi per jam | Terjawab | EDA menunjukkan pola jam, hari, dan bulan, sedangkan *feature importance* menunjukkan fitur *lag* (terutama `Global_intensity_lag_1`, `lag_1`, `lag_168`) dan fitur jam sebagai kontributor terbesar. |
| 3. Algoritma regresi paling akurat untuk prediksi per jam pada data masa depan | Terjawab | HistGradientBoosting memberikan hasil terbaik (RMSE `0,4537 kW`) pada data uji kronologis yang tidak pernah dilihat model. |

#### Apakah Setiap Goal Tercapai?
| Goal | Status | Penjelasan |
| :--- | :---: | :--- |
| 1. Dataset per jam yang bersih, terstruktur, dan bebas *data leakage* | Tercapai | `0` *missing values*, `34.421` baris × `25` kolom siap pakai, dan *time-based split* mencegah kebocoran data masa depan. |
| 2. Identifikasi pola harian, mingguan, bulanan, dan kontribusi fitur | Tercapai | Pola musiman terlihat pada EDA dan kontribusi fitur terukur lewat *feature importance*. |
| 3. Model terbaik dengan MAE dan RMSE serendah mungkin serta $R^2$ setinggi mungkin | Tercapai sebagian | Model terbaik berhasil dipilih dan terbukti lebih baik daripada *baseline*. Namun $R^2$ sebesar `0,6117` berarti masih ada sekitar 39% variasi yang belum dijelaskan, dan rata-rata kesalahan `0,31 kW` masih cukup besar dibandingkan rata-rata konsumsi `1,09 kW`. Sasaran "serendah/setinggi mungkin" bersifat relatif, sehingga masih ada ruang perbaikan. |

#### Apakah Setiap Solution Statement Berdampak?
1. **Ridge Regression (baseline):** Berdampak sebagai tolok ukur. Dengan $R^2$ `0,5250`, terbukti bahwa hubungan linear saja sudah menjelaskan lebih dari separuh variasi konsumsi. Angka ini menjadi pembanding objektif untuk menilai apakah model yang lebih kompleks benar-benar sepadan.
2. **Random Forest:** Berdampak nyata. RMSE turun ~8,6% dan MAE turun ~11,9% dari baseline. Model ini juga menjadi sumber *feature importance* yang menjawab Problem Statement 2.
3. **HistGradientBoosting:** Berdampak paling besar. RMSE turun ~9,6% dan MAE turun ~12,2% dari baseline, serta menjadi model terbaik. Dampak tambahan terhadap Random Forest kecil (~1,1% pada RMSE), sehingga keputusan memilihnya lebih didukung oleh konsistensi keunggulannya di semua metrik daripada selisih yang besar.

Secara keseluruhan, rangkaian solusi (persiapan data bebas kebocoran, *feature engineering* berbasis *lag* dan waktu, serta perbandingan tiga algoritma) secara efektif menjawab seluruh *problem statement*, dan model akhir mampu menjelaskan sekitar **61,2%** variasi konsumsi listrik per jam dengan rata-rata kesalahan sekitar `0,31 kW`.

### Rekomendasi Pengembangan
- *Hyperparameter tuning* dengan `TimeSeriesSplit` agar pemilihan parameter tidak bergantung pada satu pembagian data.
- Penambahan data eksternal seperti cuaca (suhu dan kelembapan yang memengaruhi pemanas air dan AC).
- Eksperimen model sekuens seperti LSTM/GRU.
