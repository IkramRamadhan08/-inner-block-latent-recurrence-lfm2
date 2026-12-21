# Handoff — Hard 10-Hop Forced Latent / v5a (2026-12-15)

## Ringkas (buat lanjut besok)
- Target: setup latent-reasoning 350M yang **jujur** menunjukkan pemakaian latent kausal dan unggul di ProsQA pada >=1 axis, sambil jaga GSM8K (belum disentuh lagi).
- Task aktif: **synthetic hard 10-hop ProsQA** (10 step target + 10 step decoy + distractor, balanced orig/swap), data di Drive `lfm_coconut/novelty/results/hard_prosqa_10hop/` (train_2k/4k, valid, test).
- Status sesi ini: **v5a belum sempat training (kena limit Colab)**. Yang sudah selesai: v1-v4 + diagnosis + implementasi v5a + smoke test lulus.

## Hasil penting (jangan dilupakan)
### Baseline
- Direct/no-CoT 4k (n100): `0.525` (0.52/0.53), n500: `0.514` (0.508/0.52), ~7.7 tok.
- Direct/no-CoT 2k n500: `0.468`.

### Forced latent v1 (per-latent MSE ke mean embedding step + latent-only decoder, warm-start direct)
- 4k n100: full `0.305`, zero `0.0` (1 tok), shuffle `0.275`.
- 4k n500 full: `0.274`.
- Bacaan: latent kausal dipakai (zero collapse), tapi konten belum benar (full ~ shuffle, jauh di bawah direct).

### v2 Step 1C (teacher-forced hidden target + curriculum k=4->7->10)
- 4k n100: full `0.37` (0.37/0.37), zero `0.0` (32 tok), shuffle `0.335` (0.35/0.32). 1083s.
- Bacaan: YELLOW. Naik, tapi gap full-shuffle cuma +3.5pp; masih slot-ish / bukan konten hop yang kuat.

### v3 Step 1D (GAGAL / rusak)
- Aux node CE full-vocab (`lm_head`) + leaky injection + RMS norm, warm-start v2 k10.
- 4k n100: full `0.0`, zero `0.0` (34 tok), shuffle `0.0` (8.6 tok). `ans_loss` naik ke ~3.9-4.2, `aux_loss` ~11.6 tidak turun.
- Penyebab: (1) injeksi diubah (leaky+norm) -> warm-start v2 tidak kompatibel, (2) aux CE full-vocab terlalu noisy, (3) 2 perubahan besar sekaligus.

### v3fix Step 1D-fix (gate GAGAL, slot-count dependence)
- Patch: injection balik ke `replace` murni (kompatibel v2), node supervision = MSE ke embedding simbol konsekuen step-t (`node_proj`), teacher-forced hidden tetap. Warm-start v2 k10.
- 4k n100: full `0.52` (0.50/0.54, 7.66 tok), zero `0.0` (1 tok), shuffle `0.50` (0.48/0.52, 7.68 tok). 1144s.
- Bacaan: performa balik ke level direct, zero collapse (causal), tapi **full ~= shuffle ~= direct** => latent dipakai sebagai "ada 10 slot", bukan isi/urutan hop.

### v4 Step 1E (per-hop node-decode CE curriculum) — GAGAL
- Curriculum depth 2->4->6->8->10, 40 step/depth, 200 step total, warm-start `hard10_direct_4k/s0`.
- 4k n100: full `0.0` (12.61 tok), zero `0.0` (32 tok), shuffle `0.0` (12.56 tok). 1948s.
- Bacaan: decode-per-hop CE tidak menyelamatkan mekanisme lama; bottleneck lebih dalam (transport state), bukan cuma bentuk loss.

## Diagnosis bottleneck (tajam)
- Semua forced-latent lama = **token-level latent recurrence** (Coconut-style): ambil hidden -> proj ke embedding -> append token baru -> forward full model lagi. Efek: posisi RoPE baru tiap step, state dipaksa lewat jalur embedding/input.
- Gejala: `zero` collapse tapi `full ~= shuffle ~= direct` (atau gagal total). Model belajar “butuh N slot”, bukan “isi hop t”.
- Notebook riset pertama (`LFM2 WITH LATENT SPACE REASONING`, https://colab.research.google.com/drive/1YfqhkhSeUgRPaHHur_Aa4NloBgYX1S1m) pernah punya bentuk awal inner-layer loop (`LatentReasoningModule` loop layer 3-4 pada full hidden sequence, tanpa re-embed/tambah token, RoPE dihitung sekali). Tapi itu belum dipakai di pipeline ProsQA akhir, belum diuji bersih, belum ada order-sensitivity objective.

## v5a yang disiapkan (BELUM selesai training karena limit)
Mekanisme: **inner-layer looped recurrence** (no re-embed, no new token / no RoPE drift).
- Prompt+suffix diproses: embeddings -> phase 1 context layers 0..7 -> phase 2 loop middle block layers 8..15 sebanyak k kali (checkpointed per iterasi) -> phase 3 remaining layers + norm + lm_head.
- Tidak append token latent baru; tidak lewat embed_tokens lagi saat loop.
- Ablations: `full` (`ablate=none`), `zero` (hidden di-zero setelah context), `noloop` (middle block sekali saja).
- InfoNCE trajectory: **belum dipakai** (`contrastive_weight=0.0`) sesuai “jangan gabung semua sekaligus”.

### Smoke test (lulus)
- Load lib OK.
- 1 step train k=10, no contrastive, checkpointed: `loss ~11.15`, `1.8s/step`, peak mem `7.34GB` di T4 (aman).
- Generate/ablations jalan (`none/zero/noloop`).

### Status run saat kena limit
- Script: `run_v5a.py` dijalankan di cell 36.
- Output terakhir: `warm start hard10_direct_4k/s0 step 150 missing 152 unexpected 0` lalu `HardLoopDataset k=10: 4000 | skipped=0` lalu cell gagal/terhenti (limit Colab). **Tidak ada step training yang tercatat.**
- Catatan: `missing 152 unexpected 0` saat warm-start perlu dicek (kemungkinan key mismatch antara CoconutEngine checkpoint dan LoopedLatentEngine; bobot `model.*` seharusnya tetap bisa masuk sebagian/seluruhnya, tapi harus diverifikasi).

## File penting (lokal)
- Plan: `C:\Users\WINDOWS 10\eight\collage\RENCANA_HARD10HOP_FORCED_LATENT.md`
- Handoff ini: `C:\Users\WINDOWS 10\eight\collage\HANDOFF_HARD10HOP_V5A_2026-12-15.md`
- Lib v5: `C:\Users\WINDOWS 10\AppData\Local\Temp\opencode\hard_forced_lib_v5.py`
- Run v5a: `C:\Users\WINDOWS 10\AppData\Local\Temp\opencode\run_v5a.py`
- Smoke v5: `C:\Users\WINDOWS 10\AppData\Local\Temp\opencode\smoke_v5_train3.py` (smoke yang lulus)
- Lib lama: `hard_forced_lib.py` (v1), `hard_forced_lib_v2.py`, `hard_forced_lib_v3.py`, `hard_forced_lib_v3fix.py`, `hard_forced_lib_v4.py`
- Setup/proto: `setup_quick.py`, `prosqa_proto.py`, `hard_data_only.py`

## File penting (Colab/Drive)
- Notebook: https://colab.research.google.com/drive/102X3-Ihvvf1z3gmNFmoUptUvdCT--ydg
- Data hard: `/content/drive/MyDrive/lfm_coconut/novelty/results/hard_prosqa_10hop/`
- Result JSONs: `/content/drive/MyDrive/lfm_coconut/novelty/results/hard10_*`
- Checkpoints: `/content/drive/MyDrive/lfm_coconut/novelty/checkpoints/`

## Cara lanjut besok (praktis)
1. Buka Colab notebook 102X3 (T4 ok). Jangan pakai L4 berbayar kecuali perlu.
2. Reconnect CDP kalau mau otomatis: jalankan Chrome debug port 9333 dengan profile temp `C:\Users\WINDOWS 10\AppData\Local\Temp\opencode\chrome-cdp-9333`.
3. Kernel fresh -> load ulang: `setup_quick.py` -> `prosqa_proto.py` -> `hard_data_only.py` + `hard_forced_lib_v5.py` (atau pakai setup_step1e pola lama).
4. **Sebelum run penuh**, cek warm-start:
   - load checkpoint `hard10_direct_4k/s0` ke LoopedLatentEngine, print missing/unexpected, pastikan bobot `model.*` benar-benar ke-load (bukan cuma traj_proj).
   - kalau mismatch berbahaya, warm-start manual hanya `model.*`.
5. Jalankan smoke 1 step: `smoke_v5_train3.py` (harus OK).
6. Jalankan v5a: `run_v5a.py` (100 step, k=10, 4k). Simpan watcher.
7. Gate n100: `full` vs `zero` vs `noloop`.
   - Hijau awal: `full` jelas di atas `noloop`/`zero` dan tidak collapse; cek juga apakah lebih baik dari direct.
   - Gate klaim kuat: `full_n500 >= direct_n500 + 3pp` dan order/content sensitivity nyata.
8. Kalau v5a masih setara direct/noloop: tambah **InfoNCE trajectory** (v5b, satu perubahan) dengan positive same-topology renamed + negatives shuffled/decoy/other.
9. Jangan sentuh GSM8K sebelum ProsQA hard-10hop lolos gate.

## Guardrail
- Satu mekanisme/perubahan per siklus, n100 gate dulu.
- Jangan klaim “latent reasoning works” hanya karena `zero` collapse; butuh bukti konten/order.
- Jangan hapus `LFM2_Latent_Clean.ipynb`.
- Simpan hasil JSON baru, nama eksperimen baru.
- “Murah” bukan batas keras; boleh retrain/reset kalau paling kausal (sesuai instruksi user), tapi tetap fokus.
