# Rencana Hard 10-Hop Forced Latent (LFM2-350M)

**Updated:** 2026-12-15  
**Notebook utama:** `LFM2_Latent_Novelty.ipynb` (remote Colab: https://colab.research.google.com/drive/102X3-Ihvvf1z3gmNFmoUptUvdCT--ydg)  
**Jangan hapus:** `LFM2_Latent_Clean.ipynb`  
**Aturan kerja:** kalau lupa konteks, baca file ini dulu sebelum eksperimen baru. Jangan melebar sebelum gate lolos.

---

## 1) Status sekarang (fakta)

### Setup
- Runtime Colab aktif via CDP port `9333` (Chrome profile temp). GPU saat ini: **T4 15.6GB** (bukan L4), tapi aman karena gradient checkpointing.
- Kernel sudah bisa di-reload dengan: `setup_resume.py` -> `prosqa_proto.py` -> `hard_forced_lib.py` (checkpointed).
- Data hard 10-hop (synthetic ProsQA, 10-step target + 10-step decoy + distractor, balanced orig/swap) ada di:
  `/content/drive/MyDrive/lfm_coconut/novelty/results/hard_prosqa_10hop/`
  (`train_2k.json`, `train_4k.json`, `valid.json`, `test.json`).

### Hasil yang sudah didapat (n100 = 200 eval rows orig+swap; n500 = 1000 rows)

**Direct/no-CoT baseline (hard 10-hop)**
- 2k (150 step): n100 `acc 0.465` (0.46/0.47), n500 `0.468` (0.472/0.464), 7.75 tok
- 4k (150 step): n100 `acc 0.525` (0.52/0.53), n500 `0.514` (0.508/0.52), 7.73 tok
- Simpan: `hard10_direct_2k_n100.json`, `hard10_direct_2k_n500.json`, `hard10_direct_4k_n100.json`, `hard10_direct_4k_n500.json`

**Forced latent nomor 2 / v1 (per-latent step loss MSE ke mean embedding teks step + latent-only answer decoder; warm-start dari direct)**
- 2k, 60 step, 882s (T4): full `0.195` (0.17/0.22), zero `0.0` (1.0 tok), shuffle `0.17` (0.15/0.19)
- 4k, 80 step, 1105s (T4): full n100 `0.305` (0.33/0.28), n500 full `0.274` (0.278/0.27), zero `0.0` (1.0 tok), shuffle `0.275` (0.29/0.26)

**Forced latent v2 Step 1C (teacher-forced hidden target + curriculum k=4->7->10, 30/30/40 step, 1083s, T4)**
- 4k n100: full `0.37` (0.37/0.37), zero `0.0` (32.0 tok), shuffle `0.335` (0.35/0.32)
- Simpan: `hard10_forced_v2_step1c_4k_n100_{full,zero,shuffle}.json`

### Bacaan jujur
- **Green kecil (mekanisme):** latent sekarang dipakai kausal (`zero` collapse). Ini perbaikan nyata vs Coconut 6-hop lama (di mana ablation tidak merusak).
- **Step 1C (teacher-forced hidden target + curriculum) = masih YELLOW:** full naik `0.305 -> 0.37` (+6.5pp), tapi shuffle juga naik `0.275 -> 0.335` (+6pp). Gap full-shuffle cuma ~`+3.5pp`, masih jauh di bawah direct `0.514`. Artinya perbaikan datang dari dinamika training/curriculum, bukan konten hop yang benar.
- **Step 1D v3 (GAGAL / RED untuk mekanisme ini):** aux node loss pakai CE full-vocab (`lm_head`) + leaky injection+RMS norm sekaligus, warm-start dari v2 k10. Hasil n100: full `0.0` (0/0, 12.51 tok), zero `0.0` (34 tok), shuffle `0.0` (8.6 tok). Log: `ans_loss` naik jadi ~3.9-4.2 (vs Step 1C ~1.45), `aux_loss` ~11.6 tidak turun (noisy/dominan), output jadi fragmen token acak. **Penyebab utama:** (1) injeksi diubah (leaky+norm) sehingga warm-start v2 tidak kompatibel, (2) aux target CE full-vocab terlalu noisy/sulit untuk latent state ini, (3) dua perubahan besar sekaligus.
- **Step 1D-fix v3fix (SELESAI, YELLOW/RED content-use):** injection `replace` kompatibel, node supervision = MSE ke embedding simbol konsekuen step-t (`node_proj`), warm-start v2 k10. Hasil 4k n100: full `0.52` (0.50/0.54, 7.66 tok), zero `0.0` (0/0, 1.0 tok), shuffle `0.50` (0.48/0.52, 7.68 tok). Train 80 step, 1144s.
- **Bacaan v3fix:** performa naik balik ke level direct (`~0.52`) dan latent tetap kausal (`zero` collapse), tapi **full ~= shuffle ~= direct**. Ini bukti "slot-count dependence", bukan content/order dependence: model butuh 10 vektor latent nyata sebagai mode switch, tapi tidak membaca isi/urutan hop. Supervisi MSE embedding terlalu lemah/tidak terhubung ke decode.
- **Status:** GATE GAGAL (tidak hijau). Butuh mekanisme baru yang memaksa konten per-hop terbaca.

## 6) Next action (satu langkah saja)

**Step 1E (DISIAPKAN, siap jalan) — per-hop node-decode curriculum (mekanisme tambal baru):**
- Lib: `C:\Users\WINDOWS 10\AppData\Local\Temp\opencode\hard_forced_lib_v4.py`
- Run: `C:\Users\WINDOWS 10\AppData\Local\Temp\opencode\run_forced_v4_step1e_4k.py`
- Mekanisme: pada depth `d`, model menghasilkan `d` latent lalu harus decode node konsekuen hop `d` (`The answer is <subj> is a <node_d>.`) dengan CE. Ini supervisi isi-per-hop yang langsung terbaca (bukan MSE embedding).
- Curriculum: `d = 2->4->6->8->10`, 40 step per depth (200 step total), warm-start awal dari `hard10_direct_4k/s0` (fresh, buang kebiasaan slot-counting v3fix), lalu lanjut dari depth sebelumnya.
- Eval gate akhir (depth 10 = final answer): `full/zero/shuffle` n100.
- Kenapa dipilih: v3fix membuktikan slot-count dependence; CE per-hop adalah intervensi paling kausal untuk memaksa konten node masuk ke latent.

**Jika 1E gagal gate:** analisis per-hop (apakah node_d bisa didecode saat depth=d? kalau ya tapi final gagal = masalah komposisi; kalau tidak = masalah representasi) lalu 1 patch berikutnya: teacher-forced latent rollout / hop-indexed slot.

**Prinsip eksekusi (update instruksi user):** "murah" bukan batas keras; boleh retrain ulang / reset mekanisme / ambil jalan lebih mahal kalau itu intervensi paling kausal. Tetap satu intervensi per siklus, dengan gate n100 + ablation.

**Tidak dikerjakan sekarang:** anchor readout (#4) kecuali sebagai diagnostik, CoT replay (#3) kecuali ada bukti forgetting.

---

## 2) Diagnosis bottleneck (kenapa belum jalan)

1. **Target step-loss terlalu kasar**: sekarang MSE ke mean embedding teks step (`LayerNorm(mean token emb)`). Ini proxy "mirip kalimat", bukan "state komputasi internal".
2. **Tanpa curriculum**: lompat langsung 10 latent penuh.
3. **Warm-start dari direct/no-CoT**: model belum pernah membentuk trace internal.
4. **Budget step moderat** (60-80) tapi sekunder jika target salah.
5. **Belum ada kontrol pause-token** (untuk bedakan "slot ekstra" vs "latent reasoning").

---

## 3) Prinsip / guardrail (jangan dilanggar)

- Jangan scale buta. Ubah 1 hal utama per eksperimen.
- Gate wajib sebelum klaim/n500 panjang: n100 + ablation (`full/zero/shuffle`) + bandingkan direct.
- **Green claim** hanya jika: `full_n500 >= direct_n500 + 3pp` DAN `full-shuffle >= 5pp` DAN `zero` drop besar.
- **Yellow**: naik tapi ~shuffle / masih <= direct => lanjut 1 eksperimen terarah saja.
- **Red untuk setup ini**: setelah Step 1C + 1A/curriculum tetap ~shuffle dan <= direct => dokumentasikan negatif.
- Simpan hasil JSON baru, nama eksperimen baru. Jangan overwrite checkpoint lama.
- Jangan sentuh GSM8K sampai ProsQA hard-10hop forced latent punya sinyal nyata.
- Jangan hapus `LFM2_Latent_Clean.ipynb`.

---

## 4) Urutan eksekusi (MATANG, IKUTI INI)

### Step 0 — Kontrol wajib (murah)
- [ ] Tambah **pause-token control** (k=10 slot, bukan latent reasoning content; token learned/fixed) pada task yang sama.
- Tujuan: pastikan gain (kalau ada) bukan cuma "ada 10 slot ekstra".
- Output: `hard10_pause_4k_n100.json` (+ n500 kalau lolos gate).

### Step 1C — Perbaiki target step-loss (PRIORITAS PERTAMA, murah)
**Ide:** ganti target dari mean embedding teks menjadi **teacher-forced hidden state** model saat membaca step text (lebih "state komputasi" daripada embedding lookup).
- Implementasi:
  - Untuk tiap step text, jalankan model teacher-forced atas token step (dengan konteks prefix+step sebelumnya sesuai desain) dan ambil hidden state last-layer posisi akhir step sebagai target.
  - Tetap pakai answer loss latent-only decoder (seperti sekarang).
  - Gunakan checkpoint warm-start yang sama (direct 4k) untuk fair comparison.
  - Tambah curriculum ringan 2-3 tahap: `k=4 -> k=7 -> k=10` (atau 5->10) agar tidak lompat langsung.
- Script baru: `hard_forced_step1c.py` / lib baru `hard_forced_lib_v2.py` (jangan rusak v1).
- Run awal: 4k, 80-100 step per stage kecil / atau total 120 step, n100 ablation.
- Nama eksperimen: `hard10_forced_v2_step1c_4k`.

**Gate Step 1C (n100 dulu):**
- Lanjut ke n500 jika `full >= 0.38` ATAU (`full - shuffle >= 5pp` dan `full >= direct_4k_n100` trend membaik).
- Stop/ubah desain jika `full ~= shuffle` dan <= 0.32.

### Step 1A — CODI-style self-distillation (jika 1C belum cukup)
**Ide:** teacher = model yang menjalankan CoT/step-visible pada soal yang sama; student = latent. Distill hidden state anchor (posisi sebelum jawaban / `<eot>`) dengan L1/L2.
- Butuh teacher CoT hard10 yang cukup bagus (train `hard10_cot_4k` dulu).
- Loss: `CE_answer_student + alpha * distill(hidden_student_anchor, hidden_teacher_anchor)` (+ opsional per-step).
- Ini lebih mahal tapi targetnya paling masuk akal.

### Step 2 — Curriculum-only control (jika perlu)
- Coconut-style curriculum (10/0 -> ... -> 0/10) dengan answer-only loss, tanpa step embedding proxy.
- Untuk memisahkan efek curriculum vs efek target supervisi.

### Step 3 — Budget tuning (hanya setelah target benar)
- 80 -> 150 -> 250 step, early-stop by valid.
- Sweep kecil: `step_weight {0.1,0.2,0.5}`, `lr {5e-6,1e-5}`.

### Step 4 — Konfirmasi & dokumentasi
- n500 untuk konfigurasi yang lolos gate.
- Tulis hasil ke `RENCANA_LFM2_LATENT_PROSQA.md` dan `Kesimpulan_*.txt`.
- Update notebook novelty/tutorial secukupnya (tanpa overclaim).

---

## 5) Cara run cepat (Colab, jangan lupa)

### Cek/reload kernel (kalau runtime mati)
1. Cek page via CDP 9333 (`colab.research.google.com/drive/102X3`).
2. Set + run cell 36 dengan: `setup_resume.py`, lalu `prosqa_proto.py`, lalu `hard_forced_lib.py`.
3. Pakai `run_cell_key.js` untuk set + click run (`click_run_9333.js`) bila Ctrl+Enter tidak trigger.

### File lokal penting
- `C:\Users\WINDOWS 10\AppData\Local\Temp\opencode\setup_resume.py`
- `C:\Users\WINDOWS 10\AppData\Local\Temp\opencode\prosqa_proto.py`
- `C:\Users\WINDOWS 10\AppData\Local\Temp\opencode\hard_forced_lib.py` (v1, checkpointed)
- `C:\Users\WINDOWS 10\AppData\Local\Temp\opencode\run_direct_hard2k.py`
- `C:\Users\WINDOWS 10\AppData\Local\Temp\opencode\run_direct_hard4k.py`
- `C:\Users\WINDOWS 10\AppData\Local\Temp\opencode\run_forced_hard2k.py`
- `C:\Users\WINDOWS 10\AppData\Local\Temp\opencode\run_forced_hard4k.py`
- `C:\Users\WINDOWS 10\AppData\Local\Temp\opencode\run_cell_key.js` / `click_run_9333.js` / `poll_9333.js`

### Hasil JSON (Drive)
`/content/drive/MyDrive/lfm_coconut/novelty/results/`
- `hard10_direct_2k_n100.json`, `hard10_direct_2k_n500.json`
- `hard10_direct_4k_n100.json`, `hard10_direct_4k_n500.json`
- `hard10_forced_2k_n100_{full,zero,shuffle}.json`
- `hard10_forced_4k_n100_{full,zero,shuffle}.json`, `hard10_forced_4k_n500_full.json`

---

## 6) Next action (satu langkah saja)

**Lakukan Step 1C sekarang:**
1. Buat `hard_forced_lib_v2.py` (jangan edit v1) dengan target step = teacher-forced hidden state step text.
2. Buat script run `run_forced_v2_step1c_4k.py` (curriculum kecil + eval full/zero/shuffle n100).
3. Jalankan di Colab cell 36, simpan JSON.
4. Evaluasi gate. Hanya lanjut n500 / Step 1A jika gate lolos.
