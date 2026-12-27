# Submission Kit (Zenodo + arXiv)

Semua bahan disiapkan supaya lu **tinggal isi `submission/.env`** lalu jalankan satu perintah. Tidak ada yang di-upload otomatis ke arXiv; Zenodo hanya bikin **draft**, lu yang klik *Publish* sendiri.

## 1) Isi `.env`
```powershell
Copy-Item submission/.env.example submission/.env
```
Lalu isi jawaban di `submission/.env` (terutama `AUTHOR_EMAIL`, `ORCID`, `AFFILIATION`, `ARXIV_ACCOUNT_EMAIL`, dan `ZENODO_TOKEN` kalau mau deposit otomatis). `.env` **di-gitignore**, jangan pernah commit.

Token Zenodo: buat di `https://zenodo.org/account/settings/github/` (atau `https://sandbox.zenodo.org/account/settings/github/` untuk tes).

## 2) Generate draf metadata + TeX ber-identitas lu
```powershell
python submission/prepare_submission.py
```
Hasil di `submission/out/` (juga di-gitignore):
- `arxiv_metadata.txt` — judul, author, abstract, kategori, comments, daftar file upload
- `arxiv_main.tex` — sumber LaTeX arXiv dengan author/affiliation dari `.env`
- `endorsement_request.txt` — template email minta endorsement personal
- `zenodo_metadata.json` — metadata deposit Zenodo

## 3) Zenodo (jejak cepat, DOI citable, 0 endorsement)
```powershell
python submission/zenodo_deposit.py --dry-run    # cek file & metadata
python submission/zenodo_deposit.py --sandbox    # tes di sandbox (disarankan dulu)
python submission/zenodo_deposit.py --live       # draft di zenodo.org
```
Yang di-upload: PDF, `.tex`, 2 figure PNG, dan zip snapshot repo (tanpa `.git`/`.env`). Script **tidak** menekan Publish; buka URL yang dicetak, cek, lalu klik *Publish* sendiri → DOI langsung jadi.

> Lisensi: **kode di repo Apache-2.0** (`LICENSE`, termasuk patent grant, aman untuk packaging on-device/komersial); **paper & figure CC BY 4.0** → `ZENODO_LICENSE=cc-by-4.0` sudah cocok. Model dasar LFM2-350M dan data ProsQA tidak di-bundel di repo, jadi cek lisensi upstream masing-masing sebelum rilis bobot turunan atau build packaging.

## Status saat ini
- Kontrol apple-to-apple n100 + n500 (GPU eval-only) **sudah masuk** ke README, paper (`.tex`/`.html`/`.pdf`), dan `v5b2_results/`.
- Konfirmasi n500 multiseed GPU (3 seed, selection-fix) **COMPLETE + pulled** (`42->400`, `123->200`, `456->300`): seed123 `0.578/0.522 (+0.056)`, seed456 `0.565/0.520 (+0.045, gap-miss)`, seed42 `0.601/0.380 (+0.221)`; mean `full 0.581?0.015 / noloop 0.474?0.066 / gap +0.107?0.081`. Direction 3/3, margin modest/high-variance. `direct 0.525` tetap hanya konteks v5a, bukan komparator adil. Tabel headline n500 sudah dikunci; lanjut tag `v0.1-poc` + Zenodo draft.
- ArXiv v1: angka n500 final sudah masuk paper; tinggal endorsement + akun arXiv (lihat bawah).

## 4) arXiv (n500 final sudah masuk; tinggal endorsement + submit)
1. Daftar/verifikasi akun di `https://arxiv.org`, cek apakah butuh endorsement (untuk submitter baru di `cs.CL` sejak Jan 2026 **wajib** endorsement personal dari penulis arXiv mapan di domain tersebut, atau email institusi + paper arXiv yang sudah di-claim).
2. START NEW SUBMISSION → `cs.CL` (secondary `cs.AI`) → sistem kirim endorsement request email → kirim template dari `submission/out/endorsement_request.txt` + kode 6 karakter ke endorser.
3. Upload `submission/out/arxiv_main.tex` + `paper/figures/*.png` (arXiv akan kompilasi TeX di server; PDF HTML ada sebagai referensi visual).
4. Tempel judul/abstract/comments dari `submission/out/arxiv_metadata.txt`, preview PDF, lalu Submit. Moderasi biasanya 1–3 hari kerja.
5. Upload `submission/out/arxiv_main.tex` + `paper/figures/*.png` (arXiv kompilasi TeX di server; PDF HTML sebagai referensi visual). Preview PDF sebelum Submit.

## Catatan jujur
- Paper ini **technical report / proof-of-concept, bukan peer-reviewed**; klaim dibatasi sengaja (1 task, 1 model), jadi jangan ditambah klaim SOTA/general saat submit.
- `paper/*.pdf` di-generate dari HTML via Chromium; `paper/*.tex` disiapkan untuk arXiv (tidak dikompilasi lokal karena tidak ada TeX distribution di mesin ini — arXiv kompilasi server-side). Cek preview di arXiv sebelum Submit.
