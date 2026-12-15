# Modul SKATER (Spatial Clustering)

Modul clustering spasial untuk proyek PBL Machine Learning Deployment.

## File
- `skater_module.py` : algoritma SKATER + tampilan Streamlit (`render_skater_module()`)
- `app.py`           : penjalan mandiri untuk uji coba modul
- `sample_data.csv`  : dataset contoh (lat, lon, atribut numerik)
- `columbus.csv`     : dataset Columbus (49 wilayah, CRIME/INC/HOVAL, kolom NEIGHBORS = tetangga Queen)
- `requirements.txt` : dependensi

## Menjalankan
```
pip install -r requirements.txt
streamlit run app.py
```

## Menggabungkan ke aplikasi kelompok
```python
from skater_module import render_skater_module
# di halaman Unsupervised, saat user memilih SKATER:
render_skater_module()
```
Jika aplikasi utama menyimpan dataset di `st.session_state["df"]`, modul memakainya langsung.
Hasil clustering tersedia di `st.session_state["unsup_result_skater"]` (DataFrame dengan kolom `Cluster`)
untuk dipakai halaman Results.

## Format dataset
CSV dengan kolom koordinat (latitude, longitude) dan minimal 1 atribut numerik.
Batas: 5 MB, 5.000 baris, 30 kolom.

## Cara kerja
1. Graf tetangga dari koordinat (KNN, jarak haversine). Graf yang terpecah disambung otomatis.
2. Bobot tepi = jarak atribut terstandardisasi antar dua observasi.
3. Minimum Spanning Tree (MST) dari graf berbobot.
4. Ulangi k-1 kali: potong tepi MST yang paling menurunkan total SSD, dengan syarat ukuran klaster >= minimum.
5. Evaluasi: Silhouette, Davies-Bouldin, Calinski-Harabasz.

## Validasi terhadap R (spdep::skater), dataset Columbus
Pengaturan agar hasil sama dengan R: koordinat Y = `Y`, X = `X`, matikan opsi haversine,
atribut = CRIME, INC, HOVAL, kriteria = "Jarak ke centroid (setara skater() di R)",
sumber ketetanggaan = "Dari kolom daftar tetangga" (ID = POLYID, tetangga = NEIGHBORS), ukuran minimum = 1.

| k | Ukuran klaster | Silhouette |
|---|---|---|
| 2 | 43, 6 | 0.2508 |
| 3 | 37, 6, 6 | 0.1395 |
| 4 | 37, 6, 4, 2 | 0.1182 |
| 5 | 35, 6, 4, 2, 2 | 0.1318 |
| 6 | 34, 6, 4, 2, 2, 1 | 0.1548 |

Total bobot MST (Euclidean) = 50.23857, sama dengan hasil R.
