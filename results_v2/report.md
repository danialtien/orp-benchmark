# ORP v2 results

Bootstrap: paired identity-level, B = 2000, seed 0.

## Summary (primary endpoint: AUC_abs(mINP))

| model | bench | domain | clean R@1 | clean mINP | AUC_abs mINP [95% CI] | AURC mINP | AUC_abs SO@10 |
|---|---|---|---|---|---|---|---|
| D | cuhk | in | 67.53 | 43.77 | 24.44 [23.20, 25.67] | 55.84 | 55.61 |
| D | icfg | cross | 37.14 | 1.89 | 0.73 [0.65, 0.83] | 38.78 | 11.65 |
| D | rstp | cross | 49.00 | 15.21 | 8.61 [7.26, 10.18] | 56.62 | 35.40 |
| D+flip | cuhk | in | 67.87 | 44.23 | 24.93 [23.66, 26.18] | 56.37 | 56.12 |
| IRRA_C1A_s0 | cuhk | in | 70.65 | 53.52 | 36.35 [34.86, 37.87] | 67.92 | 67.29 |
| IRRA_C1A_s1 | cuhk | in | 70.99 | 53.46 | 36.25 [34.72, 37.80] | 67.80 | 67.22 |
| IRRA_C1A_s2 | cuhk | in | 70.06 | 53.38 | 35.88 [34.43, 37.39] | 67.21 | 67.03 |
| IRRA_C1_s0 | cuhk | in | 69.57 | 54.69 | 28.60 [27.37, 29.87] | 52.28 | 58.62 |
| IRRA_C1_s1 | cuhk | in | 70.01 | 54.65 | 28.90 [27.62, 30.23] | 52.88 | 59.05 |
| IRRA_C1_s2 | cuhk | in | 69.90 | 54.69 | 28.76 [27.51, 30.01] | 52.59 | 59.11 |
| IRRA_PKA_s0 | cuhk | in | 70.96 | 53.35 | 36.20 [34.71, 37.72] | 67.86 | 67.24 |
| IRRA_PKA_s1 | cuhk | in | 70.92 | 53.10 | 36.05 [34.52, 37.59] | 67.90 | 67.15 |
| IRRA_PKA_s2 | cuhk | in | 70.39 | 53.22 | 35.71 [34.23, 37.23] | 67.10 | 66.93 |
| IRRA_PK_s0 | cuhk | in | 69.92 | 54.69 | 28.62 [27.37, 29.91] | 52.33 | 58.78 |
| IRRA_PK_s1 | cuhk | in | 70.39 | 54.54 | 28.70 [27.41, 30.01] | 52.62 | 58.95 |
| IRRA_PK_s2 | cuhk | in | 70.26 | 54.56 | 28.62 [27.35, 29.86] | 52.46 | 59.06 |
| irra_published | cuhk | in | 73.16 | 50.27 | 26.77 [25.51, 28.04] | 53.24 | 58.22 |
| irra_published | icfg | in | 63.45 | 7.91 | 3.02 [2.70, 3.38] | 38.15 | 24.71 |
| irra_published | rstp | in | 60.15 | 25.32 | 15.90 [13.61, 18.32] | 62.79 | 47.44 |
| irra_published+flip | cuhk | in | 73.44 | 50.83 | 27.34 [26.08, 28.64] | 53.78 | 58.80 |
| irra_published+flip | icfg | in | 63.67 | 8.13 | 3.14 [2.81, 3.51] | 38.59 | 25.13 |
| irra_published+flip | rstp | in | 59.40 | 26.16 | 16.26 [13.94, 18.69] | 62.18 | 48.01 |
| rde | cuhk | in | 75.83 | 51.42 | 28.68 [27.36, 30.03] | 55.79 | 60.50 |
| rde | icfg | in | 67.69 | 7.85 | 3.02 [2.69, 3.39] | 38.55 | 26.57 |
| rde | rstp | in | 65.00 | 28.06 | 17.89 [15.30, 20.66] | 63.74 | 50.61 |
| tbps_clip | cuhk | in | 73.54 | 49.25 | 26.11 [24.81, 27.40] | 53.01 | 56.36 |
| tbps_clip | icfg | in | 65.05 | 7.84 | 3.06 [2.68, 3.46] | 39.02 | 26.36 |
| tbps_clip | rstp | in | 59.65 | 25.87 | 15.60 [13.22, 18.09] | 60.32 | 46.57 |
| tbps_clip+flip | cuhk | in | 73.47 | 49.82 | 26.76 [25.43, 28.08] | 53.72 | 57.10 |
| tbps_clip+flip | icfg | in | 65.37 | 8.07 | 3.19 [2.80, 3.60] | 39.54 | 26.81 |
| tbps_clip+flip | rstp | in | 60.10 | 26.23 | 15.91 [13.55, 18.34] | 60.66 | 46.95 |
| tbps_clip_simplified | cuhk | in | 72.66 | 48.81 | 25.29 [24.06, 26.55] | 51.82 | 55.54 |
| tbps_clip_simplified | icfg | in | 64.52 | 8.20 | 3.04 [2.67, 3.43] | 37.13 | 25.79 |
| tbps_clip_simplified | rstp | in | 62.10 | 25.86 | 15.38 [13.03, 17.85] | 59.46 | 46.45 |
| tbps_clip_simplified+flip | cuhk | in | 72.76 | 49.24 | 26.06 [24.81, 27.35] | 52.93 | 56.25 |
| tbps_clip_simplified+flip | icfg | in | 65.00 | 8.46 | 3.19 [2.80, 3.58] | 37.68 | 26.30 |
| tbps_clip_simplified+flip | rstp | in | 61.70 | 26.32 | 15.74 [13.35, 18.25] | 59.78 | 46.87 |

## G1 (excess over deg_max, CI > 0, on >= 4 in-domain models per benchmark)

`*` = extended control levels not scored yet for that model (prereg values repeated).

| bench | levels | models | pass | G1 | passing | matched cells |
|---|---|---|---|---|---|---|
| cuhk | prereg | 5 | 5 | PASS | D irra_published rde tbps_clip tbps_clip_simplified | D:12/15 irra_published:11/15 rde:11/15 tbps_clip:15/15 tbps_clip_simplified:10/15 |
| cuhk | extended | 5 | 5 | PASS | D irra_published rde tbps_clip tbps_clip_simplified | D:15/15 irra_published:15/15 rde:15/15 tbps_clip:15/15 tbps_clip_simplified:15/15 |
| icfg | prereg | 4 | 0 | fail |  | irra_published:7/15 rde:7/15 tbps_clip:12/15 tbps_clip_simplified:9/15 |
| icfg | extended | 4 | 0 | fail |  | irra_published:15/15 rde:15/15 tbps_clip:15/15 tbps_clip_simplified:15/15 |
| rstp | prereg | 4 | 0 | fail |  | irra_published:6/15 rde:7/15 tbps_clip:12/15 tbps_clip_simplified:8/15 |
| rstp | extended | 4 | 0 | fail |  | irra_published:15/15 rde:15/15 tbps_clip:15/15 tbps_clip_simplified:15/15 |

## H2: grid-mean occlusion excess in log Div (prereg control levels)

| model | bench | domain | control | excess [95% CI] | cells | pass |
|---|---|---|---|---|---|---|
| D | cuhk | in | null | -0.186 [-0.212, -0.160] | 15/15 | False |
| D | cuhk | in | deg_max | 0.129 [0.078, 0.149] | 12/15 | True |
| D | cuhk | in | deg_blur | 0.162 [0.118, 0.191] | 12/15 | True |
| D | cuhk | in | deg_downscale | 0.046 [0.009, 0.068] | 4/15 | True |
| D | cuhk | in | deg_jpeg | -0.008 [-0.019, 0.027] | 3/15 | False |
| D | cuhk | in | deg_noise | 0.006 [-0.030, 0.051] | 6/15 | False |
| D | icfg | cross | null | 0.863 [0.789, 0.936] | 15/15 | True |
| D | icfg | cross | deg_max | -0.265 [-0.375, -0.184] | 8/15 | False |
| D | icfg | cross | deg_blur | -0.218 [-0.327, -0.112] | 8/15 | False |
| D | icfg | cross | deg_downscale | -0.199 [-0.261, -0.061] | 3/15 | False |
| D | icfg | cross | deg_jpeg | -0.078 [-0.181, -0.029] | 2/15 | False |
| D | icfg | cross | deg_noise | -0.229 [-0.325, -0.133] | 7/15 | False |
| D | rstp | cross | null | 0.143 [0.063, 0.221] | 15/15 | True |
| D | rstp | cross | deg_max | -0.144 [-0.335, -0.057] | 6/15 | False |
| D | rstp | cross | deg_blur | -0.088 [-0.264, 0.036] | 6/15 | False |
| D | rstp | cross | deg_downscale | -0.029 [-0.094, 0.097] | 3/15 | False |
| D | rstp | cross | deg_jpeg | 0.001 [-0.065, 0.089] | 3/15 | False |
| D | rstp | cross | deg_noise | -0.120 [-0.303, 0.010] | 6/15 | False |
| irra_published | cuhk | in | null | -0.221 [-0.247, -0.194] | 15/15 | False |
| irra_published | cuhk | in | deg_max | 0.128 [0.102, 0.171] | 11/15 | True |
| irra_published | cuhk | in | deg_blur | 0.192 [0.160, 0.227] | 11/15 | True |
| irra_published | cuhk | in | deg_downscale | 0.063 [0.012, 0.079] | 4/15 | True |
| irra_published | cuhk | in | deg_jpeg | 0.010 [-0.057, 0.037] | 2/15 | False |
| irra_published | cuhk | in | deg_noise | -0.013 [-0.041, 0.021] | 7/15 | False |
| irra_published | icfg | in | null | 0.606 [0.556, 0.656] | 15/15 | True |
| irra_published | icfg | in | deg_max | -0.384 [-0.471, -0.290] | 7/15 | False |
| irra_published | icfg | in | deg_blur | -0.252 [-0.310, -0.158] | 7/15 | False |
| irra_published | icfg | in | deg_downscale | -0.083 [-0.151, -0.022] | 2/15 | False |
| irra_published | icfg | in | deg_jpeg | -0.134 [-0.165, -0.067] | 3/15 | False |
| irra_published | icfg | in | deg_noise | -0.375 [-0.463, -0.267] | 7/15 | False |
| irra_published | rstp | in | null | 0.008 [-0.053, 0.070] | 15/15 | False |
| irra_published | rstp | in | deg_max | -0.086 [-0.179, 0.026] | 6/15 | False |
| irra_published | rstp | in | deg_blur | -0.035 [-0.105, 0.069] | 5/15 | False |
| irra_published | rstp | in | deg_downscale | 0.018 [-0.031, 0.091] | 2/15 | False |
| irra_published | rstp | in | deg_jpeg | -0.046 [-0.102, 0.066] | 2/15 | False |
| irra_published | rstp | in | deg_noise | -0.076 [-0.173, 0.039] | 6/15 | False |
| rde | cuhk | in | null | -0.222 [-0.247, -0.197] | 15/15 | False |
| rde | cuhk | in | deg_max | 0.098 [0.059, 0.125] | 11/15 | True |
| rde | cuhk | in | deg_blur | 0.146 [0.113, 0.177] | 11/15 | True |
| rde | cuhk | in | deg_downscale | 0.048 [0.007, 0.066] | 4/15 | True |
| rde | cuhk | in | deg_jpeg | 0.002 [-0.047, 0.023] | 2/15 | False |
| rde | cuhk | in | deg_noise | -0.023 [-0.047, 0.019] | 7/15 | False |
| rde | icfg | in | null | 0.576 [0.517, 0.636] | 15/15 | True |
| rde | icfg | in | deg_max | -0.366 [-0.451, -0.283] | 7/15 | False |
| rde | icfg | in | deg_blur | -0.243 [-0.315, -0.163] | 7/15 | False |
| rde | icfg | in | deg_downscale | -0.143 [-0.205, -0.085] | 2/15 | False |
| rde | icfg | in | deg_jpeg | -0.110 [-0.173, -0.056] | 2/15 | False |
| rde | icfg | in | deg_noise | -0.352 [-0.435, -0.250] | 7/15 | False |
| rde | rstp | in | null | -0.049 [-0.105, 0.011] | 15/15 | False |
| rde | rstp | in | deg_max | -0.079 [-0.160, 0.006] | 7/15 | False |
| rde | rstp | in | deg_blur | -0.057 [-0.147, 0.024] | 6/15 | False |
| rde | rstp | in | deg_downscale | 0.027 [-0.014, 0.088] | 3/15 | False |
| rde | rstp | in | deg_jpeg | 0.008 [-0.030, 0.077] | 3/15 | False |
| rde | rstp | in | deg_noise | -0.050 [-0.138, 0.039] | 7/15 | False |
| tbps_clip | cuhk | in | null | -0.231 [-0.259, -0.203] | 15/15 | False |
| tbps_clip | cuhk | in | deg_max | 0.164 [0.114, 0.192] | 15/15 | True |
| tbps_clip | cuhk | in | deg_blur | 0.213 [0.166, 0.247] | 15/15 | True |
| tbps_clip | cuhk | in | deg_downscale | 0.009 [-0.008, 0.061] | 5/15 | False |
| tbps_clip | cuhk | in | deg_jpeg | -0.005 [-0.030, 0.016] | 2/15 | False |
| tbps_clip | cuhk | in | deg_noise | 0.067 [0.029, 0.095] | 11/15 | True |
| tbps_clip | icfg | in | null | 0.671 [0.606, 0.742] | 15/15 | True |
| tbps_clip | icfg | in | deg_max | -0.659 [-0.799, -0.539] | 12/15 | False |
| tbps_clip | icfg | in | deg_blur | -0.680 [-0.869, -0.545] | 7/15 | False |
| tbps_clip | icfg | in | deg_downscale | -0.048 [-0.135, 0.014] | 2/15 | False |
| tbps_clip | icfg | in | deg_jpeg | -0.082 [-0.150, -0.019] | 4/15 | False |
| tbps_clip | icfg | in | deg_noise | -0.354 [-0.468, -0.254] | 12/15 | False |
| tbps_clip | rstp | in | null | 0.043 [-0.023, 0.116] | 15/15 | False |
| tbps_clip | rstp | in | deg_max | -0.233 [-0.414, -0.090] | 12/15 | False |
| tbps_clip | rstp | in | deg_blur | -0.123 [-0.248, 0.016] | 7/15 | False |
| tbps_clip | rstp | in | deg_downscale | 0.016 [-0.042, 0.103] | 3/15 | False |
| tbps_clip | rstp | in | deg_jpeg | 0.006 [-0.058, 0.084] | 3/15 | False |
| tbps_clip | rstp | in | deg_noise | -0.225 [-0.416, -0.069] | 12/15 | False |
| tbps_clip_simplified | cuhk | in | null | -0.223 [-0.250, -0.195] | 15/15 | False |
| tbps_clip_simplified | cuhk | in | deg_max | 0.043 [0.011, 0.077] | 10/15 | True |
| tbps_clip_simplified | cuhk | in | deg_blur | 0.119 [0.083, 0.149] | 10/15 | True |
| tbps_clip_simplified | cuhk | in | deg_downscale | 0.027 [-0.008, 0.054] | 4/15 | False |
| tbps_clip_simplified | cuhk | in | deg_jpeg | 0.010 [-0.015, 0.029] | 2/15 | False |
| tbps_clip_simplified | cuhk | in | deg_noise | 0.043 [0.011, 0.077] | 10/15 | True |
| tbps_clip_simplified | icfg | in | null | 0.709 [0.646, 0.779] | 15/15 | True |
| tbps_clip_simplified | icfg | in | deg_max | -0.395 [-0.520, -0.289] | 9/15 | False |
| tbps_clip_simplified | icfg | in | deg_blur | -0.111 [-0.198, -0.027] | 7/15 | False |
| tbps_clip_simplified | icfg | in | deg_downscale | -0.057 [-0.140, 0.013] | 2/15 | False |
| tbps_clip_simplified | icfg | in | deg_jpeg | -0.138 [-0.176, -0.024] | 3/15 | False |
| tbps_clip_simplified | icfg | in | deg_noise | -0.395 [-0.520, -0.288] | 9/15 | False |
| tbps_clip_simplified | rstp | in | null | 0.039 [-0.027, 0.111] | 15/15 | False |
| tbps_clip_simplified | rstp | in | deg_max | -0.106 [-0.240, -0.003] | 8/15 | False |
| tbps_clip_simplified | rstp | in | deg_blur | 0.003 [-0.129, 0.068] | 5/15 | False |
| tbps_clip_simplified | rstp | in | deg_downscale | 0.040 [-0.018, 0.097] | 2/15 | False |
| tbps_clip_simplified | rstp | in | deg_jpeg | 0.025 [-0.055, 0.070] | 2/15 | False |
| tbps_clip_simplified | rstp | in | deg_noise | -0.096 [-0.232, 0.039] | 8/15 | False |

## H2: grid-mean occlusion excess in log Div (extended control levels)

| model | bench | domain | control | excess [95% CI] | cells | pass |
|---|---|---|---|---|---|---|
| D | cuhk | in | null | -0.186 [-0.212, -0.160] | 15/15 | False |
| D | cuhk | in | deg_max | 0.053 [0.015, 0.078] | 15/15 | True |
| D | cuhk | in | deg_blur | 0.187 [0.153, 0.219] | 15/15 | True |
| D | cuhk | in | deg_downscale | 0.177 [0.145, 0.208] | 15/15 | True |
| D | cuhk | in | deg_jpeg | 0.063 [0.025, 0.095] | 15/15 | True |
| D | cuhk | in | deg_noise | 0.061 [0.023, 0.094] | 15/15 | True |
| irra_published | cuhk | in | null | -0.221 [-0.247, -0.194] | 15/15 | False |
| irra_published | cuhk | in | deg_max | 0.072 [0.033, 0.099] | 15/15 | True |
| irra_published | cuhk | in | deg_blur | 0.239 [0.209, 0.267] | 15/15 | True |
| irra_published | cuhk | in | deg_downscale | 0.229 [0.199, 0.258] | 15/15 | True |
| irra_published | cuhk | in | deg_jpeg | 0.073 [0.032, 0.107] | 14/15 | True |
| irra_published | cuhk | in | deg_noise | 0.072 [0.034, 0.108] | 15/15 | True |
| irra_published | icfg | in | null | 0.606 [0.556, 0.656] | 15/15 | True |
| irra_published | icfg | in | deg_max | -0.561 [-0.662, -0.467] | 15/15 | False |
| irra_published | icfg | in | deg_blur | -0.208 [-0.286, -0.131] | 15/15 | False |
| irra_published | icfg | in | deg_downscale | -0.266 [-0.322, -0.170] | 11/15 | False |
| irra_published | icfg | in | deg_jpeg | -0.015 [-0.086, 0.050] | 15/15 | False |
| irra_published | icfg | in | deg_noise | -0.557 [-0.658, -0.460] | 15/15 | False |
| irra_published | rstp | in | null | 0.008 [-0.053, 0.070] | 15/15 | False |
| irra_published | rstp | in | deg_max | -0.286 [-0.478, -0.137] | 15/15 | False |
| irra_published | rstp | in | deg_blur | -0.118 [-0.298, 0.026] | 15/15 | False |
| irra_published | rstp | in | deg_downscale | -0.031 [-0.156, 0.074] | 10/15 | False |
| irra_published | rstp | in | deg_jpeg | -0.167 [-0.296, -0.034] | 15/15 | False |
| irra_published | rstp | in | deg_noise | -0.267 [-0.460, -0.084] | 15/15 | False |
| rde | cuhk | in | null | -0.222 [-0.247, -0.197] | 15/15 | False |
| rde | cuhk | in | deg_max | 0.050 [0.016, 0.076] | 15/15 | True |
| rde | cuhk | in | deg_blur | 0.190 [0.159, 0.218] | 15/15 | True |
| rde | cuhk | in | deg_downscale | 0.197 [0.168, 0.225] | 15/15 | True |
| rde | cuhk | in | deg_jpeg | 0.040 [0.003, 0.074] | 14/15 | True |
| rde | cuhk | in | deg_noise | 0.063 [0.027, 0.096] | 15/15 | True |
| rde | icfg | in | null | 0.576 [0.517, 0.636] | 15/15 | True |
| rde | icfg | in | deg_max | -0.478 [-0.581, -0.392] | 15/15 | False |
| rde | icfg | in | deg_blur | -0.124 [-0.203, -0.046] | 15/15 | False |
| rde | icfg | in | deg_downscale | -0.268 [-0.320, -0.164] | 11/15 | False |
| rde | icfg | in | deg_jpeg | 0.012 [-0.057, 0.075] | 15/15 | False |
| rde | icfg | in | deg_noise | -0.470 [-0.572, -0.380] | 15/15 | False |
| rde | rstp | in | null | -0.049 [-0.105, 0.011] | 15/15 | False |
| rde | rstp | in | deg_max | -0.278 [-0.455, -0.156] | 15/15 | False |
| rde | rstp | in | deg_blur | -0.249 [-0.416, -0.100] | 15/15 | False |
| rde | rstp | in | deg_downscale | -0.109 [-0.207, -0.015] | 8/15 | False |
| rde | rstp | in | deg_jpeg | -0.062 [-0.164, 0.038] | 15/15 | False |
| rde | rstp | in | deg_noise | -0.203 [-0.381, -0.043] | 15/15 | False |
| tbps_clip | cuhk | in | null | -0.231 [-0.259, -0.203] | 15/15 | False |
| tbps_clip | cuhk | in | deg_max | 0.089 [0.051, 0.118] | 15/15 | True |
| tbps_clip | cuhk | in | deg_blur | 0.213 [0.177, 0.248] | 15/15 | True |
| tbps_clip | cuhk | in | deg_downscale | 0.200 [0.167, 0.235] | 15/15 | True |
| tbps_clip | cuhk | in | deg_jpeg | 0.041 [0.006, 0.090] | 13/15 | True |
| tbps_clip | cuhk | in | deg_noise | 0.115 [0.077, 0.152] | 15/15 | True |
| tbps_clip | icfg | in | null | 0.671 [0.606, 0.742] | 15/15 | True |
| tbps_clip | icfg | in | deg_max | -1.098 [-1.233, -0.959] | 15/15 | False |
| tbps_clip | icfg | in | deg_blur | -1.098 [-1.231, -0.957] | 15/15 | False |
| tbps_clip | icfg | in | deg_downscale | -0.813 [-0.899, -0.625] | 11/15 | False |
| tbps_clip | icfg | in | deg_jpeg | -0.023 [-0.118, 0.052] | 15/15 | False |
| tbps_clip | icfg | in | deg_noise | -0.385 [-0.483, -0.288] | 15/15 | False |
| tbps_clip | rstp | in | null | 0.043 [-0.023, 0.116] | 15/15 | False |
| tbps_clip | rstp | in | deg_max | -0.452 [-0.647, -0.301] | 15/15 | False |
| tbps_clip | rstp | in | deg_blur | -0.434 [-0.627, -0.252] | 15/15 | False |
| tbps_clip | rstp | in | deg_downscale | -0.206 [-0.368, -0.049] | 9/15 | False |
| tbps_clip | rstp | in | deg_jpeg | -0.039 [-0.176, 0.086] | 14/15 | False |
| tbps_clip | rstp | in | deg_noise | -0.249 [-0.443, -0.092] | 15/15 | False |
| tbps_clip_simplified | cuhk | in | null | -0.223 [-0.250, -0.195] | 15/15 | False |
| tbps_clip_simplified | cuhk | in | deg_max | 0.056 [0.023, 0.090] | 15/15 | True |
| tbps_clip_simplified | cuhk | in | deg_blur | 0.225 [0.189, 0.259] | 15/15 | True |
| tbps_clip_simplified | cuhk | in | deg_downscale | 0.172 [0.141, 0.228] | 13/15 | True |
| tbps_clip_simplified | cuhk | in | deg_jpeg | 0.013 [-0.031, 0.046] | 13/15 | False |
| tbps_clip_simplified | cuhk | in | deg_noise | 0.096 [0.054, 0.134] | 15/15 | True |
| tbps_clip_simplified | icfg | in | null | 0.709 [0.646, 0.779] | 15/15 | True |
| tbps_clip_simplified | icfg | in | deg_max | -0.597 [-0.698, -0.496] | 15/15 | False |
| tbps_clip_simplified | icfg | in | deg_blur | -0.177 [-0.273, -0.076] | 14/15 | False |
| tbps_clip_simplified | icfg | in | deg_downscale | -0.152 [-0.236, -0.069] | 9/15 | False |
| tbps_clip_simplified | icfg | in | deg_jpeg | -0.006 [-0.074, 0.082] | 14/15 | False |
| tbps_clip_simplified | icfg | in | deg_noise | -0.597 [-0.698, -0.495] | 15/15 | False |
| tbps_clip_simplified | rstp | in | null | 0.039 [-0.027, 0.111] | 15/15 | False |
| tbps_clip_simplified | rstp | in | deg_max | -0.318 [-0.502, -0.153] | 15/15 | False |
| tbps_clip_simplified | rstp | in | deg_blur | -0.206 [-0.370, -0.035] | 13/15 | False |
| tbps_clip_simplified | rstp | in | deg_downscale | -0.094 [-0.217, 0.039] | 9/15 | False |
| tbps_clip_simplified | rstp | in | deg_jpeg | -0.097 [-0.224, 0.044] | 14/15 | False |
| tbps_clip_simplified | rstp | in | deg_noise | -0.292 [-0.479, -0.097] | 15/15 | False |

## H2 by occluder geometry: excess over deg_max (prereg control levels)

| model | bench | domain | geometry | excess [95% CI] | cells | CI > 0 |
|---|---|---|---|---|---|---|
| D | cuhk | in | torso | -0.056 [-0.101, -0.037] | 4/5 | False |
| D | cuhk | in | cutout | 0.195 [0.152, 0.229] | 5/5 | True |
| D | cuhk | in | foliage | 0.265 [0.153, 0.307] | 3/5 | True |
| D | icfg | cross | torso | -0.383 [-0.499, -0.274] | 4/5 | False |
| D | icfg | cross | cutout | -0.147 [-0.279, -0.077] | 4/5 | False |
| D | icfg | cross | foliage | n/a | 0/5 | - |
| D | rstp | cross | torso | -0.126 [-0.385, -0.059] | 3/5 | False |
| D | rstp | cross | cutout | -0.161 [-0.352, 0.010] | 3/5 | False |
| D | rstp | cross | foliage | n/a | 0/5 | - |
| irra_published | cuhk | in | torso | -0.092 [-0.118, -0.038] | 4/5 | False |
| irra_published | cuhk | in | cutout | 0.249 [0.208, 0.287] | 5/5 | True |
| irra_published | cuhk | in | foliage | 0.269 [0.218, 0.351] | 2/5 | True |
| irra_published | icfg | in | torso | -0.466 [-0.550, -0.326] | 4/5 | False |
| irra_published | icfg | in | cutout | -0.274 [-0.394, -0.174] | 3/5 | False |
| irra_published | icfg | in | foliage | n/a | 0/5 | - |
| irra_published | rstp | in | torso | -0.139 [-0.245, -0.056] | 3/5 | False |
| irra_published | rstp | in | cutout | -0.033 [-0.141, 0.113] | 3/5 | False |
| irra_published | rstp | in | foliage | n/a | 0/5 | - |
| rde | cuhk | in | torso | -0.087 [-0.114, -0.049] | 4/5 | False |
| rde | cuhk | in | cutout | 0.188 [0.126, 0.220] | 5/5 | True |
| rde | cuhk | in | foliage | 0.243 [0.148, 0.290] | 2/5 | True |
| rde | icfg | in | torso | -0.480 [-0.567, -0.375] | 4/5 | False |
| rde | icfg | in | cutout | -0.214 [-0.327, -0.128] | 3/5 | False |
| rde | icfg | in | foliage | n/a | 0/5 | - |
| rde | rstp | in | torso | -0.112 [-0.219, -0.038] | 4/5 | False |
| rde | rstp | in | cutout | -0.034 [-0.121, 0.075] | 3/5 | False |
| rde | rstp | in | foliage | n/a | 0/5 | - |
| tbps_clip | cuhk | in | torso | -0.057 [-0.104, -0.033] | 5/5 | False |
| tbps_clip | cuhk | in | cutout | 0.144 [0.104, 0.182] | 5/5 | True |
| tbps_clip | cuhk | in | foliage | 0.406 [0.324, 0.468] | 5/5 | True |
| tbps_clip | icfg | in | torso | -0.832 [-1.086, -0.720] | 5/5 | False |
| tbps_clip | icfg | in | cutout | -0.572 [-0.709, -0.376] | 5/5 | False |
| tbps_clip | icfg | in | foliage | -0.444 [-0.644, -0.265] | 2/5 | False |
| tbps_clip | rstp | in | torso | -0.290 [-0.495, -0.158] | 5/5 | False |
| tbps_clip | rstp | in | cutout | -0.193 [-0.381, -0.035] | 5/5 | False |
| tbps_clip | rstp | in | foliage | -0.194 [-0.526, 0.057] | 2/5 | False |
| tbps_clip_simplified | cuhk | in | torso | -0.095 [-0.129, -0.065] | 4/5 | False |
| tbps_clip_simplified | cuhk | in | cutout | 0.137 [0.098, 0.175] | 5/5 | True |
| tbps_clip_simplified | cuhk | in | foliage | 0.125 [0.048, 0.218] | 1/5 | True |
| tbps_clip_simplified | icfg | in | torso | -0.560 [-0.692, -0.447] | 4/5 | False |
| tbps_clip_simplified | icfg | in | cutout | -0.264 [-0.405, -0.139] | 5/5 | False |
| tbps_clip_simplified | icfg | in | foliage | n/a | 0/5 | - |
| tbps_clip_simplified | rstp | in | torso | -0.196 [-0.338, -0.057] | 4/5 | False |
| tbps_clip_simplified | rstp | in | cutout | -0.015 [-0.196, 0.085] | 4/5 | False |
| tbps_clip_simplified | rstp | in | foliage | n/a | 0/5 | - |

## H2 by occluder geometry: excess over deg_max (extended control levels)

| model | bench | domain | geometry | excess [95% CI] | cells | CI > 0 |
|---|---|---|---|---|---|---|
| D | cuhk | in | torso | -0.119 [-0.157, -0.093] | 5/5 | False |
| D | cuhk | in | cutout | 0.134 [0.090, 0.171] | 5/5 | True |
| D | cuhk | in | foliage | 0.145 [0.085, 0.188] | 5/5 | True |
| irra_published | cuhk | in | torso | -0.115 [-0.152, -0.090] | 5/5 | False |
| irra_published | cuhk | in | cutout | 0.167 [0.121, 0.205] | 5/5 | True |
| irra_published | cuhk | in | foliage | 0.163 [0.101, 0.209] | 5/5 | True |
| irra_published | icfg | in | torso | -0.610 [-0.719, -0.515] | 5/5 | False |
| irra_published | icfg | in | cutout | -0.403 [-0.527, -0.291] | 5/5 | False |
| irra_published | icfg | in | foliage | -0.672 [-0.807, -0.537] | 5/5 | False |
| irra_published | rstp | in | torso | -0.306 [-0.486, -0.171] | 5/5 | False |
| irra_published | rstp | in | cutout | -0.096 [-0.300, 0.043] | 5/5 | False |
| irra_published | rstp | in | foliage | -0.455 [-0.748, -0.172] | 5/5 | False |
| rde | cuhk | in | torso | -0.117 [-0.149, -0.091] | 5/5 | False |
| rde | cuhk | in | cutout | 0.120 [0.080, 0.151] | 5/5 | True |
| rde | cuhk | in | foliage | 0.147 [0.093, 0.193] | 5/5 | True |
| rde | icfg | in | torso | -0.623 [-0.731, -0.531] | 5/5 | False |
| rde | icfg | in | cutout | -0.325 [-0.445, -0.233] | 5/5 | False |
| rde | icfg | in | foliage | -0.486 [-0.625, -0.357] | 5/5 | False |
| rde | rstp | in | torso | -0.239 [-0.419, -0.136] | 5/5 | False |
| rde | rstp | in | cutout | -0.155 [-0.342, -0.017] | 5/5 | False |
| rde | rstp | in | foliage | -0.441 [-0.733, -0.224] | 5/5 | False |
| tbps_clip | cuhk | in | torso | -0.112 [-0.150, -0.084] | 5/5 | False |
| tbps_clip | cuhk | in | cutout | 0.131 [0.091, 0.163] | 5/5 | True |
| tbps_clip | cuhk | in | foliage | 0.249 [0.181, 0.311] | 5/5 | True |
| tbps_clip | icfg | in | torso | -1.287 [-1.455, -1.130] | 5/5 | False |
| tbps_clip | icfg | in | cutout | -0.828 [-0.994, -0.660] | 5/5 | False |
| tbps_clip | icfg | in | foliage | -1.180 [-1.346, -0.997] | 5/5 | False |
| tbps_clip | rstp | in | torso | -0.434 [-0.676, -0.267] | 5/5 | False |
| tbps_clip | rstp | in | cutout | -0.258 [-0.504, -0.095] | 5/5 | False |
| tbps_clip | rstp | in | foliage | -0.663 [-0.906, -0.385] | 5/5 | False |
| tbps_clip_simplified | cuhk | in | torso | -0.149 [-0.188, -0.115] | 5/5 | False |
| tbps_clip_simplified | cuhk | in | cutout | 0.119 [0.080, 0.153] | 5/5 | True |
| tbps_clip_simplified | cuhk | in | foliage | 0.197 [0.141, 0.274] | 5/5 | True |
| tbps_clip_simplified | icfg | in | torso | -0.780 [-0.903, -0.669] | 5/5 | False |
| tbps_clip_simplified | icfg | in | cutout | -0.264 [-0.405, -0.139] | 5/5 | False |
| tbps_clip_simplified | icfg | in | foliage | -0.749 [-0.911, -0.582] | 5/5 | False |
| tbps_clip_simplified | rstp | in | torso | -0.330 [-0.537, -0.179] | 5/5 | False |
| tbps_clip_simplified | rstp | in | cutout | -0.110 [-0.299, 0.030] | 5/5 | False |
| tbps_clip_simplified | rstp | in | foliage | -0.514 [-0.824, -0.187] | 5/5 | False |

## Comparisons / G3

| base | new | bench | d AUC_abs mINP | d clean R@1 | G3 |
|---|---|---|---|---|---|
| IRRA_PK_s0 | IRRA_C1_s0 | cuhk | -0.03 [-0.08, 0.03] | -0.34 [-0.69, 0.00] | False |
| IRRA_PK_s1 | IRRA_C1_s1 | cuhk | 0.20 [0.14, 0.25] | -0.37 [-0.70, -0.05] | True |
| IRRA_PK_s2 | IRRA_C1_s2 | cuhk | 0.14 [0.09, 0.20] | -0.36 [-0.69, -0.05] | True |
| IRRA_PKA_s0 | IRRA_C1A_s0 | cuhk | 0.15 [0.09, 0.21] | -0.31 [-0.61, -0.03] | True |
| IRRA_PKA_s1 | IRRA_C1A_s1 | cuhk | 0.19 [0.13, 0.26] | 0.06 [-0.25, 0.36] | True |
| IRRA_PKA_s2 | IRRA_C1A_s2 | cuhk | 0.17 [0.10, 0.25] | -0.32 [-0.70, 0.05] | True |
