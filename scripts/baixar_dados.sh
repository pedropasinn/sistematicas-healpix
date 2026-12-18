#!/usr/bin/env bash
# Baixa os mapas públicos das LRGs do DESI (Zhou et al. 2023) usados pelo projeto
# para dados/lrg_xcorr/. Cerca de 1 GB. Retoma downloads interrompidos.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=https://data.desi.lbl.gov/public/papers/c3/lrg_xcorr_2023/v1
MISC=(hp_in_des_256_ring.fits.gz imaging_systematics_maps_and_weights_128.fits
      imaging_systematics_maps_and_weights_256.fits lrg_pzbins_specz_stats_16.fits
      lrg_pzbins_specz_stats_32.fits pixweight-dr7.1-0.22.0_stardens_64_ring.fits README.txt)
DNDZ=(extended_lrg_pz_dndz_iron_v0.4_dz_0.02.txt main_lrg_pz_dndz_decals_des_iron_v0.4_dz_0.02.txt
      main_lrg_pz_dndz_iron_v0.4_dz_0.01.txt main_lrg_pz_dndz_iron_v0.4_dz_0.02.txt README.txt)
baixar() { mkdir -p "dados/lrg_xcorr/$1"; curl -fL --retry 3 -C - -o "dados/lrg_xcorr/$1/$2" "$BASE/$1/$2"; }
for f in "${MISC[@]}"; do baixar misc "$f"; done
for f in "${DNDZ[@]}"; do baixar redshift_dist "$f"; done
echo "Pronto: dados/lrg_xcorr/"
