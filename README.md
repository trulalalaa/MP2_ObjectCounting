# Mini Project 2 — Object Counting (Hitung Jumlah Mobil)

**Nama:** Bagas Aryo Dananjoyo  
**NRP:** 5024241031  
**Mata Kuliah:** Pengolahan Citra dan Video

---

## 1. Jumlah Mobil Terdeteksi
Berdasarkan hasil pemrosesan *pipeline* pengolahan citra yang telah dikembangkan, terdapat **31 mobil** (30 horizontal & 1 merah) yang berhasil terdeteksi secara akurat pada area parkir.

## 2. Penjelasan Pipeline
Pendekatan mutakhir ini menggunakan teknik kombinasi **Sliding Window, Hough Lines, dan Region-based Morphology**. Berikut penjelasan detail langkah pengolahannya:

1. **Color Space Exploration**: Mengonversi citra RGB awal ke beberapa ruang warna (Grayscale, HSV, LAB) untuk menganalisis fitur *channel* warna yang paling membedakan aspal, garis parkir, dan mobil.
2. **Parking Line Mask (Hough Lines)**: Mengekstraksi fitur garis putih marka parkir menggunakan filter HSV, deteksi tepi Canny, dan **HoughLinesP**. Hasilnya digunakan sebagai *mask* negatif agar garis parkir tidak disalahartikan sebagai mobil.
3. **Evidence Mask (Contrast & Color)**: Membuat *evidence map* untuk melacak lokasi kandidat mobil dengan menggabungkan:
    - *Local difference/Contrast*: Mencari perbedaan warna yang tajam akibat bentuk/tekstur mobil dibandingkan aspal menggunakan `cv2.absdiff` dan Gaussian Blur ekstrim (sebagai *background* simulasi).
    - *Dark Glass/Shadow*: Menganalisis *lightness channel* (dari LAB) yang gelap akibat kaca mobil atau bayangan tegas.
    - *Saturation*: Mengambil warna *solid* dan merefleksikannya dalam HSV.
4. **Sliding Window & Local Maxima**: *Evidence mask* selanjutnya dimasukkan ke dalam teknik *sliding-window/box-filter* untuk menghasilkan `score_map` beresolusi tinggi. Posisi optimal mobil (*peak*) dicari dengan teknik ekstrasi **Local Maxima** dan difilter agar letak kandidat mobil yang tumpang tindih tereliminasi (Non-Maximum Suppression manual). 
5. **Red Car Specific Filter**: Deteksi spesifik tambahan dilakukan untuk memfilter mobil merah yang seringkali memiliki pantulan warna ekstrem yang bisa meleset dari detektor kontras konvensional, menggunakan filter *threshold* warna HSV.

## 3. Visualisasi Tahapan

### Original Image
<!-- Masukkan gambar input/parking.jpg di sini -->
![Original](input/parking.jpg)

### Step 1: Parking Line Mask
![Line Mask](output/steps/01_mask_garis.png)

### Step 2: Car Evidence Mask (Morphology & Contrast)
![Evidence Mask](output/steps/02_mask_kandidat.png)

### Step 3: Red Car Mask
![Red Car Mask](output/steps/03_mask_merah.png)

### Step 4: Sliding Window Score Map (Heatmap)
![Score Map](output/steps/04_peta_skor.png)

### Final Result (Bounding Box)
<!-- Masukkan gambar result.png di sini -->
![Result](output/result.png)

## 4. Analisis
- **Kendala yang Dihadapi:** 
  - Mobil yang terpotong sebagian di ujung pinggir atas (*top-edge*) memerlukan penanganan ukuran *sliding-window* yang berbeda dari mobil yang utuh.
  - Sangat menuntut *fine-tuning* pada parameter kalibrasi jarak *local maxima suppression* dan ukuran filter (*box width & height*) karena setiap lokasi foto parkiran akan memiliki perbandingan pixel-to-meter yang berbeda.
- **Akurasi:** 
  Akurasi telah meningkat sangat drastis (dari sebelumnya hanya ~12 menjadi **31 mobil** terdeteksi). Program saat ini telah berhasil menyaring garis marka parkir dengan sangat baik sehingga mengurangi *false positive*, dan membedakan mobil yang saling berdekatan menggunakan teknik lokalisasi puncak matriks (*peak extraction*).
- **Apa yang Bisa Ditingkatkan:** 
  Jika perspektif kameranya lebih miring (bukan *top-down/aerial* penuh), *sliding-window size* harus di-*scale* dinamis (lebih kecil di area atas yang jauh, lebih besar di bawah). Selain itu, adaptasi metode `cv2.matchTemplate` jika bentuk mobil seragam.

## 5. Cara Menjalankan Program
Pastikan *environment* Python Anda telah terinstall *library* yang dibutuhkan:
```bash
pip install opencv-python numpy matplotlib
```

Jalankan file Python melalui terminal:
```bash
python counting.py
```
Program akan memproses gambar dari folder `input/` secara otomatis, serta menghasilkan citra *output* akhir (bounding box) di dalam folder `output/` beserta visualisasi setiap langkah (termasuk *heatmap*) di dalam folder `output/steps/`.
