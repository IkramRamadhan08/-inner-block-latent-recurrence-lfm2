# LFM2-350M Looping Latent - Hard 10-hop ProsQA (v5b2, n100 + n500 confirm)

Ringkasan jujur dari eksperimen yang *lolos gate perilaku/kausal*.

## Apa yang dibuat
- Model: LiquidAI/LFM2-350M (hybrid conv-attn, 350M).
- Mekanisme: **inner-block latent recurrence** - blok tengah layer 8-15 di-loop k=10 kali pada hidden state full sequence (tanpa re-embed token baru, tanpa nambah token CoT). Warm-start dari checkpoint v5a.
- Training: **blok loop 8-15 di-unfreeze** (fix kritis; sebelumnya beku) + answer CE + auxiliary per-step node-readout CE (linear head 1024->N simbol), 400 step = 1 epoch (4k contoh hard 10-hop), grad_accum 4, lr 1e-5.
- Evaluasi: hard 10-hop ProsQA, ablation ull / noloop / zero, max_new=32.

## Hasil n100 gate — LULUS (perilaku/kausal)
| mode | acc | orig | swap |
|---|---:|---:|---:|
| ull (loop aktif) | **0.615** | 0.63 | 0.60 |
| 
oloop (1 pass, tanpa loop ulang) | 0.415 | 0.44 | 0.39 |
| zero (state loop dinolkan) | 0.000 | 0.00 | 0.00 |

- Baseline direct (tanpa loop, dari run sebelumnya): **0.525**.
- Delta: ull - direct = +0.09, ull - noloop = +0.20.
- Early-decode answer NLL vs kedalaman loop: k=0: 9.575 -> k=2: 0.192 -> k=4: 0.091 -> k=6: 0.077 -> k=8: 0.075 -> k=10: 0.077 (turun tajam, lalu datar) -> loop dipakai bertahap, bukan shortcut.

## Hasil n500 confirm — LULUS (GREEN)
| mode | acc |
|---|---:|
| ull | **0.601** |
| 
oloop | 0.380 |
| zero | 0.000 |

- Delta: ull - direct = +0.076, ull - noloop = +0.221 (n=500, orig+swap = 1000 varian).
- Gate check: ull>0.555 PASS, gap>=0.05 PASS, zero collapse PASS.
- Arti: gain bukan noise n100; terkonfirmasi di n500.

## Apa artinya
- Loop latent-nya **benar-benar membantu secara kausal** pada task hard multi-hop ini (bukan pajangan): ablation + kurva early-decode konsisten, dan n500 confirm lolos.
- Fix yang menentukan: **unfreeze blok loop** (layer 8-15). Sebelum di-unfreeze (v5a) hasil ull == direct 0.525.

## Yang BELUM terbukti (jujur)
- 
ode_acc (probe linear node-per-step) = **~0.017** (sekitar chance 0.01), node-CE tidak turun bermakna (4.17->4.09, chance ln100=4.605). Jadi kita **belum** bisa klaim "representasi node per-step terbaca linear".
- Bukti ini n100 + n500 confirm, tapi masih **1 seed, 1 task/model**. Belum GSM8K / belum multi-seed.
- Ini bukan klaim SOTA; ini *small mechanistic case study*.

## Novelty (kandidat, perlu konfirmasi seed ulang / task lain)
1. Inner-block latent recurrence pada model hybrid conv-attn kecil (LFM2-350M) memberi gain kausal terukur di hard 10-hop ProsQA (+7.6pp vs direct, +22.1pp vs noloop, n500).
2. Syarat praktis: blok loop harus di-unfreeze; kalau beku, loop inert.
3. Disosiasi: gain perilaku/kausal nyata, tapi probe node linear tetap chance (decodable != causal / carrier mungkin bukan hidden posisi itu).

## File di folder ini
- hard10_loop_v5b2_4k_n100_summary.json — ringkasan gate n100.
- hard10_loop_v5b2_4k_n100_{full,noloop,zero}.json — hasil n100 per mode.
- hard10_loop_v5b2_4k_n500_summary.json — ringkasan confirm n500 (GREEN).
- hard10_loop_v5b2_4k_n500_{full,noloop,zero}.json — hasil n500 per mode.
- hard10_loop_v5b2_4k_ckpt_sweep_nodeacc.json — sweep node_acc per checkpoint.
- hard10_loop_v5b2_4k_early_decode_loss.json — kurva NLL vs kedalaman loop.
- kaggle_v5b2_gate.ipynb — notebook reproduce n100 (Kaggle T4, Internet ON, Run All).
