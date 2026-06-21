import cv2
import numpy as np
import os
from pathlib import Path

def setup_folders():
    Path("output/steps").mkdir(parents=True, exist_ok=True)

def bounding_box_aman(box, shape):
    tinggi_img, lebar_img = shape[:2]
    x1, y1, x2, y2 = box
    return (
        max(0, min(lebar_img - 1, x1)),
        max(0, min(tinggi_img - 1, y1)),
        max(1, min(lebar_img, x2)),
        max(1, min(tinggi_img, y2)),
    )

def buat_mask_garis_parkir(citra_bgr):
    abu = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2HSV)

    mask_putih = cv2.inRange(hsv, (0, 0, 150), (179, 80, 255))
    tepi_putih = cv2.Canny(mask_putih, 50, 150)
    
    garis_hough = cv2.HoughLinesP(tepi_putih, 1, np.pi/180, 120, minLineLength=160, maxLineGap=30)
    
    kanvas_garis = np.zeros_like(abu)
    if garis_hough is None:
        return kanvas_garis

    for garis in garis_hough[:, 0, :]:
        x1, y1, x2, y2 = garis
        dx, dy = x2 - x1, y2 - y1
        sudut = abs(np.degrees(np.arctan2(dy, dx)))
        sudut_terkecil = min(sudut, 180 - sudut)
        panjang = np.hypot(dx, dy)

        if panjang > 150 and (sudut_terkecil < 8 or abs(sudut_terkecil - 90) < 8):
            cv2.line(kanvas_garis, (x1, y1), (x2, y2), 255, 13)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    return cv2.dilate(kanvas_garis, kernel, iterations=1)

def buat_mask_kandidat_mobil(citra_bgr, mask_garis):
    abu = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2LAB)

    _, saturasi, value = cv2.split(hsv)
    lightness = lab[:, :, 0]

    bg_aspal = cv2.GaussianBlur(abu, (0, 0), 55)
    beda_lokal = cv2.absdiff(abu, bg_aspal)

    mask_kontras = beda_lokal > 42
    mask_warna = (saturasi > 45) & (value > 45)
    mask_gelap = (lightness < 75) & ((beda_lokal > 25) | (saturasi > 35))

    bukti_mobil = (mask_kontras | mask_warna | mask_gelap).astype(np.uint8) * 255
    bukti_mobil = cv2.bitwise_and(bukti_mobil, cv2.bitwise_not(mask_garis))

    kernel_buka = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_lebar = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    
    bukti_mobil = cv2.morphologyEx(bukti_mobil, cv2.MORPH_OPEN, kernel_buka, iterations=1)
    bukti_mobil = cv2.dilate(bukti_mobil, kernel_lebar, iterations=1)
    return bukti_mobil

def ekstrak_titik_puncak(peta_skor, batas_bawah, lebar_hapus, tinggi_hapus):
    peta_kerja = peta_skor.copy()
    tinggi_peta, lebar_peta = peta_kerja.shape
    titik_puncak = []

    while True:
        _, skor_maks, _, lokasi_maks = cv2.minMaxLoc(peta_kerja)
        if skor_maks < batas_bawah:
            break

        x, y = lokasi_maks
        titik_puncak.append((x, y, float(skor_maks)))

        x1 = max(0, x - lebar_hapus // 2)
        x2 = min(lebar_peta, x + lebar_hapus // 2)
        y1 = max(0, y - tinggi_hapus // 2)
        y2 = min(tinggi_peta, y + tinggi_hapus // 2)
        
        peta_kerja[y1:y2, x1:x2] = 0

    return titik_puncak

def cari_mobil_parkir(citra_bgr, mask_bukti):
    tinggi, lebar = citra_bgr.shape[:2]

    lebar_jendela = max(80, int(round(lebar * 0.136)))
    tinggi_jendela = max(45, int(round(tinggi * 0.096)))
    
    hapus_w = int(round(lebar_jendela * 1.43))
    hapus_h = int(round(tinggi_jendela * 1.43))

    bukti_float = mask_bukti.astype(np.float32) / 255.0
    peta_panas = cv2.boxFilter(
        bukti_float, ddepth=-1, ksize=(lebar_jendela, tinggi_jendela),
        normalize=True, borderType=cv2.BORDER_REPLICATE
    )

    puncak_lokal = ekstrak_titik_puncak(peta_panas, 0.70, hapus_w, hapus_h)

    hasil_deteksi = []
    for x, y, skor in puncak_lokal:
        if y > tinggi - tinggi_jendela * 0.25:
            continue

        kotak = bounding_box_aman(
            (x - lebar_jendela // 2, y - tinggi_jendela // 2, 
             x + lebar_jendela // 2, y + tinggi_jendela // 2), 
             citra_bgr.shape
        )
        hasil_deteksi.append({"kotak": kotak, "tipe": "normal"})

    # Cek mobil yang terpotong di tepi atas
    tinggi_tepi = max(35, int(round(tinggi_jendela * 0.38)))
    peta_tepi = cv2.boxFilter(
        bukti_float, ddepth=-1, ksize=(lebar_jendela, tinggi_tepi),
        normalize=True, borderType=cv2.BORDER_REPLICATE
    )
    peta_tepi[tinggi_tepi:, :] = 0

    puncak_tepi = ekstrak_titik_puncak(peta_tepi, 0.40, int(round(lebar_jendela * 1.67)), tinggi_tepi * 2)

    for x, _, skor in puncak_tepi:
        kotak = bounding_box_aman(
            (x - lebar_jendela // 2, 0, x + lebar_jendela // 2, tinggi_tepi), citra_bgr.shape
        )
        tengah_x = (kotak[0] + kotak[2]) / 2
        
        duplikat = False
        for deteksi in hasil_deteksi:
            kotak_ada = deteksi["kotak"]
            tengah_ada = (kotak_ada[0] + kotak_ada[2]) / 2
            
            cek_atas = kotak_ada[1] < tinggi_tepi * 1.2
            cek_kolom = abs(tengah_x - tengah_ada) < lebar_jendela * 0.6
            
            if cek_atas and cek_kolom:
                duplikat = True
                break

        if not duplikat:
            hasil_deteksi.append({"kotak": kotak, "tipe": "tepi_atas"})

    return hasil_deteksi, peta_panas

def cari_mobil_merah(citra_bgr):
    hsv = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2HSV)
    merah_bawah = cv2.inRange(hsv, (0, 70, 80), (12, 255, 255))
    merah_atas = cv2.inRange(hsv, (170, 70, 80), (179, 255, 255))
    mask_merah = cv2.bitwise_or(merah_bawah, merah_atas)

    kernel_buka = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_tutup = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    
    mask_merah = cv2.morphologyEx(mask_merah, cv2.MORPH_OPEN, kernel_buka, iterations=1)
    mask_merah = cv2.morphologyEx(mask_merah, cv2.MORPH_CLOSE, kernel_tutup, iterations=2)

    kontur, _ = cv2.findContours(mask_merah, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    hasil_merah = []
    tinggi_img, lebar_img = citra_bgr.shape[:2]

    for k in kontur:
        luas = cv2.contourArea(k)
        x, y, w, h = cv2.boundingRect(k)
        rasio = h / max(1, w)

        if luas < lebar_img * tinggi_img * 0.001:
            continue
        if rasio < 1.5:
            continue

        pad_x, pad_y = int(w * 0.08), int(h * 0.04)
        kotak = bounding_box_aman((x - pad_x, y - pad_y, x + w + pad_x, y + h + pad_y), citra_bgr.shape)
        hasil_merah.append({"kotak": kotak, "tipe": "merah"})

    return hasil_merah, mask_merah

def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    setup_folders()

    path_gambar = "input/parking.jpg"
    citra = cv2.imread(path_gambar)
    if citra is None:
        print("Gagal memuat gambar parkir!")
        return

    # Proses utama
    mask_garis = buat_mask_garis_parkir(citra)
    mask_bukti = buat_mask_kandidat_mobil(citra, mask_garis)

    mobil_umum, peta_panas = cari_mobil_parkir(citra, mask_bukti)
    mobil_merah, mask_merah = cari_mobil_merah(citra)

    # Gabungkan dan urutkan hasil
    semua_mobil = mobil_umum + mobil_merah
    biasa = [m for m in semua_mobil if m["tipe"] != "tepi_atas"]
    tepi = [m for m in semua_mobil if m["tipe"] == "tepi_atas"]
    
    biasa.sort(key=lambda item: (item["kotak"][1], item["kotak"][0]))
    tepi.sort(key=lambda item: (item["kotak"][1], item["kotak"][0]))
    hasil_akhir = biasa + tepi

    # Simpan langkah-langkah
    cv2.imwrite("output/steps/01_mask_garis.png", mask_garis)
    cv2.imwrite("output/steps/02_mask_kandidat.png", mask_bukti)
    cv2.imwrite("output/steps/03_mask_merah.png", mask_merah)
    
    peta_normal = cv2.normalize(peta_panas, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite("output/steps/04_peta_skor.png", cv2.applyColorMap(peta_normal, cv2.COLORMAP_JET))

    # Gambar kotak di gambar asli
    kanvas = citra.copy()
    for i, mobil in enumerate(hasil_akhir, 1):
        x1, y1, x2, y2 = mobil["kotak"]
        warna = (0, 255, 0) if mobil["tipe"] in ["normal", "tepi_atas"] else (0, 128, 255)
        
        cv2.rectangle(kanvas, (x1, y1), (x2, y2), warna, 4)
        cv2.putText(kanvas, str(i), (x1 + 8, y1 + 38), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3, cv2.LINE_AA)

    total = len(hasil_akhir)
    cv2.putText(kanvas, f"Total Mobil: {total}", (1260, 95), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 255), 5, cv2.LINE_AA)
    cv2.imwrite("output/result.png", kanvas)

    print(f"File gambar: {path_gambar}")
    print(f"Mobil biasa terdeteksi: {len(mobil_umum)}")
    print(f"Mobil merah terdeteksi: {len(mobil_merah)}")
    print(f"Total semua mobil: {total}")

if __name__ == "__main__":
    main()
