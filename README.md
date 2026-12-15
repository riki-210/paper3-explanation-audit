# Auditing explanations of medical-imaging classifiers

Code for the explanation audit (Paper 3): five tests applied to three explanation methods
(Grad-CAM, attention rollout, superpixel permutation SHAP) on musculoskeletal radiographs
(MURA, DINOv2 classifiers) and brain MRI (ADNI, ResNet34 classifiers), plus a localisation
test on GRAZPEDWRI-DX.

## The five tests and where the code is
- Faithfulness (deletion/insertion gain over a random-order control): run_explain.py, run_explain_mri.py, p3/metrics.py
- Model dependence (cascading randomisation): run_sanity_shap.py, p3/sanity.py
- Stability across seeds and SHAP sampler noise: run_seed_stability_mri.py, run_shap_noise.py, run_shap_noise_mri.py
- Planted-marker shortcut benchmark: run_planted.py, run_planted_mri.py, p3/shortcut.py
- Localisation on GRAZPEDWRI-DX: graz/
- Occlusion analysis: run_occlusion.py, run_occlusion_mri.py
- Statistics (patient-clustered bootstrap, Holm correction): p3/stats.py, analyse.py
- Tables and figures: make_tables.py, make_figures.py, make_matched_random.py, mri_faith_ci.py
- PBS job files (gpu queue): jobs/ ; aggregated results: tables_all.md

## Data
- MURA and GRAZPEDWRI-DX are public; download them from their original sources.
- ADNI data are NOT included and cannot be redistributed. Access is by application at https://adni.loni.usc.edu.
- No per-scan or per-subject results are included; tables_all.md holds aggregated results only.
- Model weights are not included.

## Notes
- Paths in the scripts and job files point to the authors' cluster and must be edited for another system.
- Environment: PyTorch 2.14.1 / transformers 5.20.2 (radiographs, GRAZ); PyTorch 2.5.1 / torchvision 0.20.1 (MRI).

## Citation
The paper is in preparation; the citation will be added after publication.

## Licence
MIT (see LICENSE).
