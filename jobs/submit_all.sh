#!/bin/bash
# Submits the 9 explanation jobs (3 regions x 3 variants). Run from the paper3 folder: bash jobs/submit_all.sh
for R in XR_ELBOW XR_HAND XR_SHOULDER; do
  for V in base base_clean base_randexcl; do
    qsub -N p3_${R#XR_}_${V} -v REGION=$R,VARIANT=$V jobs/full_explain.pbs
  done
done
