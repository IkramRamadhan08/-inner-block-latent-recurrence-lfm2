# Submission Kit (Zenodo + arXiv)

Bahan submission disiapkan di `submission/out/` (di-gitignore) dari `submission/.env`. **Tidak ada yang di-upload otomatis**: `zenodo_deposit.py` hanya membuat draft, dan publikasi final Zenodo v3 dilakukan manual lewat browser.

## 1) Isi `.env`
```powershell
Copy-Item submission/.env.example submission/.env
```
Lalu isi `AUTHOR_EMAIL`, `ORCID`, `ARXIV_ACCOUNT_EMAIL`, `ARXIV_ENDORSER_NAME`, dan `ZENODO_TOKEN` bila memakai deposit lewat API. `.env` **di-gitignore**, jangan pernah commit.

Token Zenodo (untuk legacy REST API dipakai script ini): `https://zenodo.org/account/settings/tokens/`. Untuk rilis saat ini, browser yang lebih mudah karena sesi login sudah tersimpan.

## 2) Generate draf metadata + TeX ber-identitas lu
```powershell
python submission/prepare_submission.py
```
Hasil di `submission/out/`:
- `arxiv_metadata.txt` — judul, author, abstract, kategori, comments, daftar 6 figure
- `arxiv_main.tex` — sumber LaTeX arXiv (disinkronkan dari `paper/lfm2_looped_latent_hard10_v5b2.tex`, author/affiliation dari `.env`)
- `endorsement_request.txt` — template email endorsement (judul & angka kanonik)
- `zenodo_metadata.json` — metadata deposit Zenodo (judul kanonik, concept DOI, GitHub + HF)

## 3) Zenodo
Rilis **v3 sudah terbit**:
- Version DOI: `10.5281/zenodo.25822306` → https://zenodo.org/records/25822306
- Concept DOI (sitasi stabil): `10.5281/zenodo.25704641` → https://doi.org/10.5281/zenodo.25704641
- 10 file final: `fig1_nll_vs_k.png`, `fig2_acc_vs_k.png`, `fig3_multiseed_n500.png`, `fig4_gap_summary.png`, `fig5_controls_n500_corrected.png`, `fig6_architecture.png`, `visual_abstract.png`, `lfm2_looped_latent_hard10_v5b2.pdf`, `lfm2_looped_latent_hard10_v5b2.tex`, `v5b2-repo-snapshot.zip`
- Lisensi: **kode Apache-2.0** (`LICENSE`, termasuk patent grant); **paper & figure CC BY 4.0** (`ZENODO_LICENSE=cc-by-4.0`). Base model `LiquidAI/LFM2-350M` dan ProQA tidak di-bundel; cek lisensi upstream sebelum rilis bobot turunan.

Untuk membuat **draft versi berikutnya** lewat API:
```powershell
python submission/zenodo_deposit.py --dry-run    # cek 10 file & metadata (tanpa upload)
python submission/zenodo_deposit.py --sandbox    # tes di sandbox
python submission/zenodo_deposit.py --live       # draft di zenodo.org
```
Script **tidak** menekan Publish; buka URL yang dicetak, cek, lalu klik *Publish* sendiri. Secara default `v5b2-repo-snapshot.zip` dipakai apa adanya agar MD5-nya tetap sama dengan v3; tambahkan `--rebuild-zip` hanya kalau mau membuat snapshot baru.

## Status saat ini
- Kontrol apple-to-apple n100 + n500 dan konfirmasi 3-seed selection-fix **COMPLETE**: seed42 `step0400` (`+0.221`), seed123 `step0200` (`+0.056`), seed456 `step0300` (`+0.045`); mean `full 0.581 +/- 0.015 / noloop 0.474 +/- 0.066 / gap +0.107 +/- 0.081`, arah 3/3, margin modest/high-variance. Angka kanonik terkunci di README, paper, HF model card, Zenodo v3, dan `v5b2_results/multiseed_n500_3seed_summary.json`.
- Tag `v0.1-poc`, Zenodo v3, dan HF model card sudah sinkron.
- **arXiv v1 belum dikirim**: butuh endorsement personal + akun arXiv (lihat bawah).

## 4) arXiv (tinggal endorsement + submit)
1. Daftar/verifikasi akun di `https://arxiv.org`. Submitter baru di `cs.CL` sejak Jan 2026 **wajib** endorsement personal dari penulis arXiv mapan di domain tersebut (atau email institusi + paper arXiv yang sudah di-claim). Set `ARXIV_ENDORSEMENT_STATUS` di `.env`.
2. START NEW SUBMISSION → `cs.CL` (secondary `cs.AI`) → sistem kirim endorsement request email → kirim template `submission/out/endorsement_request.txt` + kode 6 karakter ke endorser.
3. Upload `submission/out/arxiv_main.tex` + `paper/figures/fig{1..6}_*.png` (arXiv kompilasi TeX di server; PDF/HTML sebagai referensi visual).
4. Tempel judul/abstract/comments dari `submission/out/arxiv_metadata.txt`, preview PDF, lalu Submit. Moderasi biasanya 1–3 hari kerja.

## Catatan jujur
- Paper ini **technical report / proof-of-concept, bukan peer-reviewed**; klaim dibatasi sengaja (1 task, 1 model), jangan ditambah klaim SOTA/general saat submit.
- `paper/*.pdf` di-generate dari HTML via Chromium; `paper/*.tex` disiapkan untuk arXiv (tidak dikompilasi lokal karena tidak ada TeX distribution di mesin ini — arXiv kompilasi server-side). Cek preview di arXiv sebelum Submit.
