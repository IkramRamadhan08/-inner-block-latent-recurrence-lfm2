# Arsip usaha (bukan hasil utama)

Folder ini bukti proses/iterasi, sengaja dipisah dari hasil yang berhasil.

- `v5a_red/` — v5a: loop kepake secara compute tapi **inert** (`full == direct 0.525`, noloop 0.50, zero 0). Akar masalah: blok loop ke-freeze.
- `v5b_partial/` — v5b: coba per-step node readout CE; training 100 step (10% epoch) terlalu pendek, runtime Colab disconnect; `node_acc` chance. Berguna sebagai diagnosa, bukan hasil final.
- `notes/` — rencana eksperimen & catatan riset (LOTUS/AGCLR/decodable!=causal) yang dipakai untuk memutuskan langkah berikutnya.
