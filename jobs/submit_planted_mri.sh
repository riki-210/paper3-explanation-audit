#!/bin/bash
# 3 rho x 3 seeds on fold 1 = 9 jobs (the cluster runs at most 5 per user; the rest wait).
cd "$(dirname "$0")/.."
for RHO in 0.5 0.9 1.0; do for SEED in 1 2 3; do
  qsub -N pm_${RHO}_$SEED -v RHO=$RHO,SEED=$SEED,FOLD=1 jobs/planted_mri.pbs
done; done
