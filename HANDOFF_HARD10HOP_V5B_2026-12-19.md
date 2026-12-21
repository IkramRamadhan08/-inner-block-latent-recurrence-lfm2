# Hard10-hop v5b — status (2026-12-19)

## Ringkasan
Run v5b (per-step node readout CE) sudah dijalankan lewat CDP di Colab `LFM2_Latent_Novelty.ipynb`
(fileId `102X3-Ihvvf1z3gmNFmoUptUvdCT--ydg`). Gateway **MERAH**; belum layak naik ke n500/GSM8K.

## Setup
- Runtime di-set ke **T4 GPU** lewat CDP.
- Drive mount gagal terus: `MessageError: credential propagation was unsuccessful` (juga setelah restart
  session dan `auth.authenticate_user()`). Solusi: tidak pakai Drive; data hard di-generate lokal dari cell 7
  (deterministik), checkpoint warm-start diunduh via `gdown` dari folder k10 v5a
  (`1ndrIzBwYhMbl7YqS3HI-Mz8__BPZ5TBX`).
- Path lokal: `/content/v5b_out/{checkpoints,logs,results}`. Checkpoint v5b:
  `/content/v5b_out/checkpoints/hard10_loop_v5b_4k/k10/latest.pt` (hilang saat runtime disconnect).

## Training
- Dataset: **4000** contoh (`HardLoopDatasetV5B k=10: 4000 | skipped=0`), test 500.
- `batch=1`, `grad_accum=4` → 100 step = **400 contoh = 10% epoch**. Jadi 100 step **kurang**,
  terutama untuk `node_head` yang start dari nol.
- 100 step, 677s. `ans_loss 0.129`, `node_ce 4.14` (chance `ln(100)=4.605`), `loss 2.20`.
- Warm start: `loaded=302/304 missing=2 unexpected=0` (2 missing = `node_head.weight/bias`).
- Tidak ada InfoNCE / pos-forward. Trajectory diambil di token prompt terakhir (`prefix_len-1`).

## Eval n100 (balanced orig+swap)
| mode | acc | keterangan |
|---|---|---|
| `node_acc` | **0.019** | 1000 step; ~chance (1%) → readout gagal |
| `noloop` | **0.540** | orig 0.53 / swap 0.55 |
| `zero` | **0.000** | collapse |
| `full` | **0.600 @ 100/200** | lengkapnya tidak terselesaikan |

Direct baseline n100 = `0.525`. v5a full = `0.525`, noloop = `0.500`.

## Insiden
Saat full eval jalan, runtime Colab **disconnect** ("inactivity/max duration"). Reconnect ke GPU ditolak:
`Cannot connect to GPU backend ... usage limits`. Frontend sudah dikembalikan ke kondisi semula
(14 cell, source cell 1/11/13 direstore). File di `/content` kemungkinan hilang.

## Keputusan gate
**MERAH**: `node_acc` tidak lebih tinggi dari chance secara bermakna; `full` belum selesai dan
`full - noloop` belum bisa dipastikan. Jangan lanjut n500/GSM8K.

## Next move (setelah kuota GPU balik)
1. Connect T4, jalankan ulang setup (cell 2, 4, 5, 7) + path cell.
2. Pertimbangkan v5c: step **400–1000** (1–2.5 epoch), `NODE_W` lebih besar, head MLP 2-layer,
   dan coba traj di posisi lain / readout dari hidden sebelum norm.
3. Ulangi gate: `full > 0.525 + ~3pp`, `full - noloop >= 5pp`, `zero` collapse, `node_acc` jelas > chance.
4. Simpan hasil ke Drive atau download ke lokal segera setelah tiap eval agar tidak hilang saat disconnect.
