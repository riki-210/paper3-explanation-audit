#!/bin/bash
# XR_HAND and XR_SHOULDER x rho 0.5/0.9/1.0 x seeds 1-3 = 18 jobs. Output: out/planted/planted_<REGION>_rho<rho>_s<seed>.json
cd "$(dirname "$0")/.."
for REGION in XR_HAND XR_SHOULDER; do for RHO in 0.5 0.9 1.0; do for SEED in 1 2 3; do
  qsub -N pl_${REGION#XR_}_${RHO}_$SEED -v REGION=$REGION,RHO=$RHO,SEED=$SEED jobs/planted_region.pbs
done; done; done
