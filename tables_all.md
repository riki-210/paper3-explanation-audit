
### out/XR_ELBOW_base  (3 runs, 100 images, 88 patients/subjects; bootstrap resamples patients/subjects)

**baseline = blur**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.033 [-0.002, 0.071] | 0.013 [-0.005, 0.030] |
| rollout | 0.089 [0.045, 0.136] | 0.052 [0.038, 0.067] |
| shap | 0.349 [0.316, 0.381] | 0.145 [0.126, 0.166] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.056 (p=0.0006); gradcam - shap = -0.315 (p=0.0006); rollout - shap = -0.259 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.039 (p=0.0006); gradcam - shap = -0.133 (p=0.0006); rollout - shap = -0.093 (p=0.0006)

**baseline = noise**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.051 [0.025, 0.080] | 0.005 [-0.010, 0.020] |
| rollout | 0.100 [0.064, 0.139] | 0.047 [0.034, 0.059] |
| shap | 0.260 [0.231, 0.292] | 0.115 [0.102, 0.128] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.049 (p=0.0006); gradcam - shap = -0.209 (p=0.0006); rollout - shap = -0.160 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.041 (p=0.0006); gradcam - shap = -0.109 (p=0.0006); rollout - shap = -0.068 (p=0.0006)

**baseline = zero**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.039 [-0.000, 0.080] | 0.045 [0.022, 0.067] |
| rollout | 0.074 [0.026, 0.125] | 0.064 [0.049, 0.078] |
| shap | 0.309 [0.278, 0.341] | 0.148 [0.131, 0.166] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.036 (p=0.004); gradcam - shap = -0.270 (p=0.0006); rollout - shap = -0.234 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.019 (p=0.0792); gradcam - shap = -0.103 (p=0.0006); rollout - shap = -0.084 (p=0.0006)


### out/XR_ELBOW_base_clean  (3 runs, 100 images, 88 patients/subjects; bootstrap resamples patients/subjects)

**baseline = blur**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.069 [0.025, 0.116] | 0.052 [0.025, 0.078] |
| rollout | 0.116 [0.059, 0.178] | 0.080 [0.060, 0.102] |
| shap | 0.450 [0.412, 0.488] | 0.140 [0.115, 0.167] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.047 (p=0.0312); gradcam - shap = -0.381 (p=0.0006); rollout - shap = -0.334 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.029 (p=0.0268); gradcam - shap = -0.088 (p=0.0006); rollout - shap = -0.059 (p=0.0006)

**baseline = noise**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.062 [0.027, 0.100] | -0.014 [-0.033, 0.006] |
| rollout | 0.146 [0.106, 0.190] | 0.055 [0.035, 0.074] |
| shap | 0.320 [0.281, 0.360] | 0.094 [0.077, 0.111] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.085 (p=0.0006); gradcam - shap = -0.258 (p=0.0006); rollout - shap = -0.174 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.069 (p=0.0006); gradcam - shap = -0.108 (p=0.0006); rollout - shap = -0.039 (p=0.0006)

**baseline = zero**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.067 [0.020, 0.117] | 0.049 [0.023, 0.075] |
| rollout | 0.109 [0.051, 0.169] | 0.077 [0.058, 0.097] |
| shap | 0.399 [0.359, 0.439] | 0.138 [0.117, 0.160] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.042 (p=0.0392); gradcam - shap = -0.332 (p=0.0006); rollout - shap = -0.290 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.028 (p=0.0344); gradcam - shap = -0.089 (p=0.0006); rollout - shap = -0.061 (p=0.0006)


### out/XR_ELBOW_base_randexcl  (3 runs, 100 images, 88 patients/subjects; bootstrap resamples patients/subjects)

**baseline = blur**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.022 [-0.019, 0.065] | 0.043 [0.015, 0.071] |
| rollout | 0.082 [0.029, 0.137] | 0.082 [0.062, 0.102] |
| shap | 0.380 [0.341, 0.417] | 0.169 [0.144, 0.196] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.060 (p=0.0006); gradcam - shap = -0.357 (p=0.0006); rollout - shap = -0.297 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.039 (p=0.004); gradcam - shap = -0.127 (p=0.0006); rollout - shap = -0.087 (p=0.0006)

**baseline = noise**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.077 [0.051, 0.105] | 0.010 [-0.008, 0.028] |
| rollout | 0.123 [0.081, 0.166] | 0.056 [0.040, 0.072] |
| shap | 0.282 [0.247, 0.320] | 0.112 [0.096, 0.130] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.045 (p=0.0052); gradcam - shap = -0.205 (p=0.0006); rollout - shap = -0.160 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.046 (p=0.0006); gradcam - shap = -0.103 (p=0.0006); rollout - shap = -0.057 (p=0.0006)

**baseline = zero**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.023 [-0.023, 0.070] | 0.060 [0.029, 0.091] |
| rollout | 0.055 [-0.005, 0.118] | 0.093 [0.072, 0.114] |
| shap | 0.335 [0.295, 0.375] | 0.179 [0.152, 0.205] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.032 (p=0.0676); gradcam - shap = -0.312 (p=0.0006); rollout - shap = -0.280 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.033 (p=0.0368); gradcam - shap = -0.119 (p=0.0006); rollout - shap = -0.086 (p=0.0006)


### out/XR_HAND_base  (3 runs, 100 images, 86 patients/subjects; bootstrap resamples patients/subjects)

**baseline = blur**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.092 [0.068, 0.120] | 0.055 [0.041, 0.070] |
| rollout | 0.050 [0.027, 0.077] | 0.024 [0.011, 0.038] |
| shap | 0.310 [0.287, 0.333] | 0.173 [0.157, 0.189] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.043 (p=0.0006); gradcam - shap = -0.217 (p=0.0006); rollout - shap = -0.260 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.031 (p=0.0006); gradcam - shap = -0.118 (p=0.0006); rollout - shap = -0.149 (p=0.0006)

**baseline = noise**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.097 [0.074, 0.121] | 0.094 [0.081, 0.106] |
| rollout | 0.028 [0.005, 0.055] | 0.027 [0.012, 0.043] |
| shap | 0.218 [0.196, 0.241] | 0.144 [0.129, 0.160] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.069 (p=0.0006); gradcam - shap = -0.121 (p=0.0006); rollout - shap = -0.190 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.067 (p=0.0006); gradcam - shap = -0.050 (p=0.0006); rollout - shap = -0.117 (p=0.0006)

**baseline = zero**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.105 [0.080, 0.131] | 0.101 [0.088, 0.113] |
| rollout | 0.025 [-0.003, 0.058] | 0.025 [0.011, 0.040] |
| shap | 0.251 [0.227, 0.276] | 0.161 [0.145, 0.177] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.080 (p=0.0006); gradcam - shap = -0.147 (p=0.0006); rollout - shap = -0.226 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.076 (p=0.0006); gradcam - shap = -0.061 (p=0.0006); rollout - shap = -0.136 (p=0.0006)


### out/XR_HAND_base_clean  (3 runs, 100 images, 86 patients/subjects; bootstrap resamples patients/subjects)

**baseline = blur**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.103 [0.068, 0.141] | 0.046 [0.023, 0.070] |
| rollout | 0.065 [0.032, 0.103] | 0.038 [0.019, 0.059] |
| shap | 0.358 [0.321, 0.394] | 0.163 [0.136, 0.192] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.038 (p=0.0006); gradcam - shap = -0.254 (p=0.0006); rollout - shap = -0.292 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.008 (p=0.388); gradcam - shap = -0.117 (p=0.0006); rollout - shap = -0.125 (p=0.0006)

**baseline = noise**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.136 [0.103, 0.173] | 0.093 [0.075, 0.112] |
| rollout | 0.044 [0.013, 0.079] | 0.026 [0.005, 0.048] |
| shap | 0.303 [0.269, 0.334] | 0.148 [0.126, 0.171] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.093 (p=0.0006); gradcam - shap = -0.166 (p=0.0006); rollout - shap = -0.259 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.068 (p=0.0006); gradcam - shap = -0.055 (p=0.0006); rollout - shap = -0.122 (p=0.0006)

**baseline = zero**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.156 [0.124, 0.189] | 0.111 [0.090, 0.133] |
| rollout | 0.040 [0.005, 0.077] | 0.030 [0.008, 0.053] |
| shap | 0.358 [0.327, 0.386] | 0.168 [0.145, 0.191] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.117 (p=0.0006); gradcam - shap = -0.201 (p=0.0006); rollout - shap = -0.318 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.082 (p=0.0006); gradcam - shap = -0.057 (p=0.0006); rollout - shap = -0.139 (p=0.0006)


### out/XR_HAND_base_randexcl  (3 runs, 100 images, 86 patients/subjects; bootstrap resamples patients/subjects)

**baseline = blur**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.109 [0.083, 0.136] | 0.064 [0.048, 0.081] |
| rollout | 0.066 [0.040, 0.094] | 0.025 [0.007, 0.044] |
| shap | 0.416 [0.393, 0.438] | 0.189 [0.169, 0.208] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.043 (p=0.002); gradcam - shap = -0.307 (p=0.0006); rollout - shap = -0.350 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.039 (p=0.0006); gradcam - shap = -0.125 (p=0.0006); rollout - shap = -0.164 (p=0.0006)

**baseline = noise**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.125 [0.100, 0.150] | 0.094 [0.078, 0.109] |
| rollout | 0.049 [0.022, 0.079] | 0.034 [0.014, 0.055] |
| shap | 0.270 [0.245, 0.295] | 0.159 [0.137, 0.181] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.076 (p=0.0006); gradcam - shap = -0.146 (p=0.0006); rollout - shap = -0.222 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.060 (p=0.0006); gradcam - shap = -0.066 (p=0.0006); rollout - shap = -0.125 (p=0.0006)

**baseline = zero**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.137 [0.109, 0.164] | 0.118 [0.102, 0.133] |
| rollout | 0.034 [0.001, 0.070] | 0.034 [0.015, 0.054] |
| shap | 0.312 [0.289, 0.335] | 0.187 [0.169, 0.205] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.103 (p=0.0006); gradcam - shap = -0.176 (p=0.0006); rollout - shap = -0.278 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.084 (p=0.0006); gradcam - shap = -0.069 (p=0.0006); rollout - shap = -0.153 (p=0.0006)


### out/XR_SHOULDER_base  (3 runs, 100 images, 89 patients/subjects; bootstrap resamples patients/subjects)

**baseline = blur**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.024 [0.004, 0.045] | 0.022 [0.002, 0.042] |
| rollout | 0.012 [-0.010, 0.035] | 0.038 [0.023, 0.054] |
| shap | 0.378 [0.352, 0.402] | 0.202 [0.177, 0.228] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.012 (p=0.226); gradcam - shap = -0.354 (p=0.0006); rollout - shap = -0.366 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.016 (p=0.098); gradcam - shap = -0.180 (p=0.0006); rollout - shap = -0.164 (p=0.0006)

**baseline = noise**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.058 [0.037, 0.080] | 0.033 [0.015, 0.051] |
| rollout | 0.054 [0.035, 0.075] | 0.031 [0.015, 0.049] |
| shap | 0.303 [0.281, 0.325] | 0.152 [0.135, 0.168] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.004 (p=0.805); gradcam - shap = -0.245 (p=0.0006); rollout - shap = -0.249 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.002 (p=0.863); gradcam - shap = -0.118 (p=0.0006); rollout - shap = -0.120 (p=0.0006)

**baseline = zero**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.055 [0.032, 0.079] | 0.045 [0.021, 0.067] |
| rollout | 0.030 [0.008, 0.054] | 0.030 [0.012, 0.048] |
| shap | 0.341 [0.319, 0.363] | 0.178 [0.158, 0.197] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.025 (p=0.028); gradcam - shap = -0.286 (p=0.0006); rollout - shap = -0.311 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.015 (p=0.203); gradcam - shap = -0.133 (p=0.0006); rollout - shap = -0.148 (p=0.0006)


### out/XR_SHOULDER_base_clean  (3 runs, 100 images, 89 patients/subjects; bootstrap resamples patients/subjects)

**baseline = blur**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.058 [0.025, 0.089] | 0.001 [-0.025, 0.031] |
| rollout | 0.051 [0.027, 0.076] | 0.034 [0.017, 0.052] |
| shap | 0.418 [0.384, 0.450] | 0.154 [0.127, 0.186] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.007 (p=0.668); gradcam - shap = -0.360 (p=0.0006); rollout - shap = -0.368 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.033 (p=0.014); gradcam - shap = -0.153 (p=0.0006); rollout - shap = -0.120 (p=0.0006)

**baseline = noise**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.038 [0.004, 0.071] | 0.040 [0.015, 0.067] |
| rollout | 0.075 [0.049, 0.101] | 0.077 [0.053, 0.102] |
| shap | 0.281 [0.254, 0.308] | 0.141 [0.115, 0.168] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.037 (p=0.0648); gradcam - shap = -0.243 (p=0.0006); rollout - shap = -0.206 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.037 (p=0.0006); gradcam - shap = -0.100 (p=0.0006); rollout - shap = -0.064 (p=0.0006)

**baseline = zero**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.079 [0.044, 0.113] | 0.023 [-0.006, 0.054] |
| rollout | 0.060 [0.030, 0.093] | 0.041 [0.024, 0.060] |
| shap | 0.358 [0.328, 0.387] | 0.155 [0.130, 0.183] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.020 (p=0.263); gradcam - shap = -0.278 (p=0.0006); rollout - shap = -0.298 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.018 (p=0.188); gradcam - shap = -0.132 (p=0.0006); rollout - shap = -0.114 (p=0.0006)


### out/XR_SHOULDER_base_randexcl  (3 runs, 100 images, 89 patients/subjects; bootstrap resamples patients/subjects)

**baseline = blur**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.034 [0.011, 0.058] | 0.040 [0.020, 0.063] |
| rollout | 0.028 [0.006, 0.050] | 0.041 [0.024, 0.060] |
| shap | 0.381 [0.354, 0.408] | 0.207 [0.176, 0.239] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.006 (p=0.603); gradcam - shap = -0.347 (p=0.0006); rollout - shap = -0.353 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.000 (p=0.968); gradcam - shap = -0.166 (p=0.0006); rollout - shap = -0.166 (p=0.0006)

**baseline = noise**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.069 [0.042, 0.095] | 0.044 [0.021, 0.068] |
| rollout | 0.059 [0.039, 0.079] | 0.050 [0.026, 0.074] |
| shap | 0.304 [0.279, 0.328] | 0.178 [0.153, 0.205] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.010 (p=0.526); gradcam - shap = -0.235 (p=0.0006); rollout - shap = -0.245 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = -0.006 (p=0.534); gradcam - shap = -0.135 (p=0.0006); rollout - shap = -0.129 (p=0.0006)

**baseline = zero**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.064 [0.037, 0.091] | 0.058 [0.035, 0.082] |
| rollout | 0.037 [0.012, 0.062] | 0.045 [0.026, 0.065] |
| shap | 0.343 [0.318, 0.368] | 0.197 [0.171, 0.223] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.028 (p=0.0184); gradcam - shap = -0.279 (p=0.0006); rollout - shap = -0.307 (p=0.0006)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - rollout = +0.013 (p=0.216); gradcam - shap = -0.139 (p=0.0006); rollout - shap = -0.152 (p=0.0006)


### out/ADNI_mri  (5 runs, 450 images, 343 patients/subjects; bootstrap resamples patients/subjects)

**baseline = blur**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.061 [0.042, 0.079] | 0.221 [0.202, 0.240] |
| shap | 0.224 [0.209, 0.239] | 0.247 [0.230, 0.264] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - shap = -0.163 (p=0.0002)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - shap = -0.027 (p=0.01)

**baseline = noise**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.053 [0.039, 0.067] | 0.131 [0.109, 0.152] |
| shap | 0.081 [0.066, 0.096] | 0.036 [0.017, 0.056] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - shap = -0.028 (p=0.0002)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - shap = +0.094 (p=0.0002)

**baseline = zero**  (gain vs random-order control; 95% bootstrap CI, resampling patients or subjects)

| method | deletion gain | insertion gain |
|---|---|---|
| gradcam | 0.071 [0.052, 0.091] | 0.156 [0.135, 0.178] |
| shap | 0.127 [0.110, 0.143] | 0.106 [0.089, 0.123] |

deletion_gain, paired differences (Holm-adjusted p):  gradcam - shap = -0.055 (p=0.0002)

insertion_gain, paired differences (Holm-adjusted p):  gradcam - shap = +0.051 (p=0.0002)

