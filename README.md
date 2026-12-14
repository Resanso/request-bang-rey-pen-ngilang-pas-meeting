# Jutsu Menghilang 🥷

Kamera virtual ala Naruto. Lakukan segel tangan **Tora (harimau) → Ushi (kerbau) → Inu (anjing)**,
badanmu hilang dalam kepulan asap dan yang terlihat hanya ruangan kosong. Lakukan lagi urutan yang
sama (atau tekan SPASI) untuk muncul kembali. Hasilnya bisa dipakai di Google Meet dan WhatsApp.

Ada dua mode:
- **Mode 3 segel** (default): urutan Tora → Ushi → Inu.
- **Mode 1 segel**: cukup **tahan satu segel ±1 detik** (default Tora). Tahan lagi untuk muncul.

Ada dua efek menghilang:
- **Efek full** (default): saat kamu tak terlihat, **seluruh gambar** diganti foto ruangan kosong
  yang tadi diambil. Bayangan, pantulan, benda yang dipegang, dan tangan yang berkedip **tidak
  terlihat sama sekali**. Supaya tidak seperti foto beku, ditambah grain kamera dan cahayanya
  mengikuti terang ruangan saat itu.
- **Efek segmen**: hanya badanmu yang dihapus per piksel. Bagian lain gambar tetap live.

Lawan bicara hanya melihat efeknya. Tulisan, kotak deteksi, dan status hanya ada di jendela preview
milikmu.

## 1. Instalasi (sekali saja, di Mac baru)

### Yang dibutuhkan

- **Mac Apple Silicon** (M1/M2/M3/M4…). Mac Intel tidak didukung (library MediaPipe yang dipakai
  hanya tersedia untuk Apple Silicon).
- **Python 3.11 atau lebih baru.** Cek di Terminal: `python3 --version`. Python bawaan macOS
  (3.9) terlalu lama. Kalau belum ada:
  1. Pasang Homebrew (kalau belum): ikuti perintah di https://brew.sh
  2. `brew install python@3.12`
- **OBS Studio** (untuk kamera virtual): unduh dari https://obsproject.com lalu pasang seperti
  aplikasi biasa, atau `brew install --cask obs`.
- **Git** (untuk mengunduh proyek ini). macOS akan menawarkan memasang "Command Line Tools" saat
  `git` pertama kali dijalankan. Klik Install.

### Unduh dan pasang

```bash
git clone https://github.com/Resanso/request-bang-rey-pen-ngilang-pas-meeting.git jutsu-menghilang
cd jutsu-menghilang
./setup.sh
```

`setup.sh` membuat lingkungan Python sendiri di folder `.venv` (tidak mengganggu Python lain),
memasang library, dan memastikan file model ada. Butuh internet dan beberapa menit.

### Aktifkan kamera virtual OBS (sekali saja)

1. Buka aplikasi **OBS Studio** (kalau ditanya wizard pengaturan, boleh dilewati).
2. Klik **Start Virtual Camera** (kanan bawah).
3. Jika muncul "System Extension Blocked": buka **System Settings → General → Login Items &
   Extensions → Camera Extensions** (atau **Privacy & Security**, gulir ke bawah), aktifkan / klik
   **Allow** untuk OBS, lalu masukkan password Mac. Kadang Mac perlu di-restart.
4. Klik **Stop Virtual Camera**, lalu **tutup OBS**. OBS tidak perlu menyala saat main jutsu.
   Kalau OBS sedang menyiarkan kamera virtualnya sendiri, skrip ini tidak bisa memakainya.

### Izin kamera untuk Terminal

Saat `./run.sh` pertama kali dijalankan, macOS akan bertanya apakah **Terminal** (atau iTerm/VS Code,
aplikasi tempat kamu menjalankan perintah) boleh memakai kamera. Klik **Allow**. Kalau terlanjur
ditolak atau muncul pesan "Webcam tidak bisa dibuka": **System Settings → Privacy & Security →
Camera**, aktifkan aplikasinya, lalu **tutup dan buka lagi** aplikasinya dan jalankan ulang.

## 2. Menjalankan

```bash
cd jutsu-menghilang      # folder hasil git clone tadi
./run.sh
```

Jendela preview akan muncul. Pastikan di kanan atas tertulis **VCAM ON**.

### Memilih mode

```bash
./run.sh                              # mode 3 segel: Tora -> Ushi -> Inu (default)
./run.sh --mode satu                  # mode 1 segel: tahan Tora 1 detik
./run.sh --mode satu --seal inu       # mode 1 segel dengan segel lain
./run.sh --mode satu --seal tora --hold 1.5 --cooldown 3   # tahan 1,5 detik, jeda 3 detik
```

Pilihan `--seal` (12 segel shio): `ne` (tikus), `ushi` (kerbau), `tora` (harimau), `u` (kelinci),
`tatsu` (naga), `mi` (ular), `uma` (kuda), `hitsuji` (kambing), `saru` (monyet), `tori` (ayam),
`inu` (anjing), `i` (babi hutan). Nama Inggris juga bisa (`tiger`, `dog`, dll.).

### Memilih efek

```bash
./run.sh                               # efek full (default)
./run.sh --efek segmen                 # efek segmen
./run.sh --efek full --no-grain        # full tanpa grain kamera
./run.sh --efek full --no-light-match  # full tanpa penyesuaian cahaya
./run.sh --mode satu --efek full       # mode dan efek bisa digabung
```

Efek juga bisa diganti saat berjalan dengan tombol **F**. Efek yang aktif tertulis di atas preview
(`EFEK: FULL` / `EFEK: SEGMEN`).

**Kapan pakai yang mana?**

| | Efek **full** | Efek **segmen** |
|---|---|---|
| Bayangan, pantulan kaca | hilang total | masih terlihat |
| Benda yang dipegang | hilang total | sering masih terlihat |
| Tepi badan / tangan berkedip | tidak ada | kadang ada |
| Yang tetap live saat kamu tak terlihat | grain dan cahaya saja (ruangannya diam) | semua selain badanmu |
| Cocok untuk | kamera diam, ruangan tenang (paling meyakinkan) | ada yang bergerak di belakangmu (orang lewat, kipas, TV, jendela) yang memang harus tetap terlihat |

Saran: pakai **full** (default). Pindah ke **segmen** kalau di belakangmu ada yang bergerak dan
lawan bicara bisa curiga karena gerakan itu "membeku" saat kamu menghilang.

Mode juga bisa diganti **langsung saat berjalan**: tekan **1** (mode 1 segel) atau **3** (mode 3
segel) di jendela preview. Mode yang aktif tertulis di bagian atas preview.

Tombol di jendela preview:

| Tombol | Fungsi |
|---|---|
| **1** | ganti ke mode 1 segel (tahan) |
| **3** | ganti ke mode 3 segel (Tora → Ushi → Inu) |
| **F** | ganti efek full ↔ segmen |
| **B** | ambil background (hitung mundur 5 detik) |
| **SPASI** | menghilang / muncul secara manual |
| **R** | reset urutan segel |
| **M** | preview mirror on/off |
| **C** | sambungkan ulang kamera virtual |
| **Q** / **ESC** | keluar |

## 3. Mengambil background (wajib sebelum jutsu pertama)

1. Letakkan Mac/kamera di posisi tetap (jangan digeser setelah ini).
2. Tekan **B**, lalu **keluar dari frame kamera** selama hitung mundur 5 detik.
3. Setelah muncul "Background tersimpan!", kembali ke depan kamera.

Background disimpan di `background.png` dan dipakai lagi saat skrip dibuka berikutnya. Ambil ulang
(tekan B) kalau kamera bergeser, ada barang yang dipindah, atau cahaya ruangan berubah banyak.

- Efek **full** memakai foto ini apa adanya, jadi pastikan saat mengambilnya ruangan rapi dan
  tidak ada kamu/bayanganmu di frame. Perubahan terang kecil (lampu meredup, awan) disesuaikan
  otomatis.
- Efek **segmen**: selama berjalan, bagian ruangan yang tidak tertutup badanmu diperbarui otomatis
  secara perlahan.

## 4. Cara melakukan segel

### Mode 1 segel (tahan)

1. Buat segelnya (default **Tora**) di depan dada dan **tahan diam**.
2. Lihat **progress bar** hijau di kiri atas preview naik dari 0% ke 100% (±1 detik).
3. Di 100% badanmu hilang dalam asap. Progress bar berubah jadi **"jeda... lepas segel dulu"**.
4. **Turunkan tangan** (lepas segel). Setelah jeda ±2 detik, buat dan tahan segel yang sama lagi
   untuk muncul kembali.

Catatan: menahan segel terus tidak akan membuatmu hilang-muncul berulang; segel harus dilepas
dulu. Kedipan deteksi sesaat (di bawah ±⅓ detik) tidak membatalkan tahanan, tapi kalau tangan
turun lebih lama dari itu, progress mulai dari 0 lagi. Segel lain diabaikan.

### Mode 3 segel (urutan)


Deskripsi di bawah hanya perkiraan; contoh gambar paling jelas ada di repo model (link di bawah). Lakukan dalam waktu ±6 detik, jeda antar segel maksimal 3 detik. Tahan **tiap segel ± ½ detik**
sampai di preview tertulis `Tora OK`, `Ushi OK`, dst.

1. **Tora (harimau)**: jari-jari saling mengunci, jari telunjuk kedua tangan menempel dan menunjuk
   ke atas, ibu jari menempel.
2. **Ushi (kerbau)**: tangan kiri tegak, tangan kanan mendatar di atas/menyilang tangan kiri
   (seperti huruf T terbalik/menyilang), punggung tangan kanan menghadap kamera.
3. **Inu (anjing)**: tangan kanan mengepal/telapak mendatar di atas, tangan kiri ditelungkupkan
   di atas punggung tangan kanan.

Tips supaya terbaca:
- Segel di depan dada, kira-kira 40–80 cm dari kamera, tangan jelas terlihat utuh.
- Cahaya terang dari depan, jangan membelakangi jendela.
- Lihat tulisan **Segel:** di kiri atas preview. Itu segel yang sedang terbaca beserta skornya.
  Kalau sering salah baca, coba sedikit putar tangan atau jalankan `./run.sh --score 0.5`.
- Segel lain di tengah urutan diabaikan, jadi tidak perlu sempurna. Untuk mode ketat:
  `./run.sh --strict`.

Contoh gambar segel: lihat repo model aslinya
https://github.com/Kazuhito00/NARUTO-HandSignDetection (bagian README).

## 5. Memilih kamera di Google Meet (Chrome)

1. Jalankan `./run.sh` dulu (VCAM ON).
2. Di Meet: klik **⋮ → Settings → Video → Camera** → pilih **OBS Virtual Camera**.
   (Atau klik panah kecil di sebelah ikon kamera.)
3. Kalau OBS Virtual Camera tidak ada di daftar: tutup semua tab Chrome lalu buka lagi, dan pastikan
   Chrome punya izin kamera (System Settings → Privacy & Security → Camera → Google Chrome).

## 6. WhatsApp

**Aplikasi WhatsApp desktop di Mac tidak bisa memilih kamera virtual** (OBS Virtual Camera tidak
muncul di daftar kamera). Jadi untuk WhatsApp pakai salah satu ini:

- **WhatsApp Web** di Google Chrome (https://web.whatsapp.com), kalau akunmu sudah punya fitur
  video call di WhatsApp Web. Saat call, pilih kamera lewat ikon kamera/gembok di address bar
  Chrome (atau Chrome → Settings → Privacy and security → Site settings → Camera) →
  **OBS Virtual Camera**.
- Kalau tidak bisa: pakai **Google Meet** (paling pasti berhasil). Kirim link Meet lewat WhatsApp.

## Kalau di Meet/WhatsApp muncul logo OBS

Logo OBS (atau gambar dari aplikasi OBS) muncul kalau:
1. **`./run.sh` tidak sedang berjalan** atau preview menulis **VCAM OFF**. Jalankan `./run.sh` dan
   biarkan jendela preview tetap terbuka selama call. Begitu skrip ditutup, Meet/WA kembali ke logo
   OBS.
2. **Aplikasi OBS sedang terbuka** dan tombol "Start Virtual Camera" di OBS aktif. Klik **Stop
   Virtual Camera** lalu **tutup OBS**, kemudian tekan **C** di preview. Skrip akan menulis
   peringatan di terminal dan di preview (`OBS terbuka!`) kalau aplikasi OBS terdeteksi.
3. Meet/WA belum memilih kamera yang benar: pilih **OBS Virtual Camera** lagi di pengaturan kamera.

## Opsi tambahan

```bash
./run.sh --camera 1        # kalau yang terbuka kamera lain (mis. iPhone/OBS sendiri)
./run.sh --no-vcam         # preview saja, tanpa kamera virtual
./run.sh --fast-seg        # segmentasi lebih ringan (tepi badan kurang rapi)
./run.sh --score 0.5       # deteksi segel lebih mudah (tapi lebih sering salah)
./run.sh --step-timeout 4 --total-timeout 8   # waktu urutan lebih longgar
.venv/bin/python -m unittest -v              # tes logika segel & efek
.venv/bin/python jutsu.py --bench 300        # ukur FPS
```

## Batasan

- Background harus diambil dengan kamera tidak bergerak. Kalau kamera/laptop bergeser, "hantu"
  ruangan akan terlihat salah, jadi tekan B lagi.
- Efek **segmen**: bayangan di dinding dan pantulan di kaca tidak ikut hilang, benda yang dipegang
  mungkin tidak ikut hilang, dan tangan yang bergerak cepat bisa sesekali "berkedip" di tepi.
  Pakai efek **full** kalau ini mengganggu.
- Efek **full**: selama kamu tak terlihat ruangannya diam (hanya grain dan cahaya yang ikut live).
  Kalau ada orang lewat di belakangmu, ia tidak akan terlihat. Kalau ada yang berubah setelah
  background diambil (barang dipindah, pintu dibuka), lawan bicara melihat keadaan lama.
- Lawan bicara melihat gambar tidak di-mirror (normal untuk kamera). Preview di-mirror supaya
  nyaman.

## Kredit

- Model deteksi segel: [Kazuhito00/NARUTO-HandSignDetection](https://github.com/Kazuhito00/NARUTO-HandSignDetection)
  (MIT, lihat `models/naruto/LICENSE`).
- Segmentasi orang: MediaPipe Selfie Segmenter (Apache 2.0).
- Segmentasi orang: file model MediaPipe di `models/*.tflite` (Apache 2.0, dari Google
  `storage.googleapis.com/mediapipe-models`).
- Kamera virtual: pyvirtualcam + OBS Virtual Camera.
