# ORP v2 results

Bootstrap: paired identity-level, B = 2000, seed 0.

## Summary (primary endpoint: AUC_abs(mINP))

| model | bench | domain | clean R@1 | clean mINP | AUC_abs mINP [95% CI] | AURC mINP | AUC_abs SO@10 |
|---|---|---|---|---|---|---|---|
| D | cuhk | in | 67.53 | 43.77 | 24.44 [23.20, 25.67] | 55.84 | 55.61 |
| D | icfg | cross | 37.14 | 1.89 | 0.73 [0.65, 0.83] | 38.78 | 11.65 |
| D | rstp | cross | 49.00 | 15.21 | 8.61 [7.26, 10.18] | 56.62 | 35.40 |
| D+aqe | cuhk | in | 67.12 | 53.63 | 30.66 [29.20, 32.15] | 57.16 | 58.41 |
| D+aqe | icfg | cross | 38.66 | 3.75 | 1.21 [1.03, 1.42] | 32.39 | 14.63 |
| D+aqe | rstp | cross | 49.40 | 19.75 | 10.72 [8.93, 12.67] | 54.28 | 36.41 |
| D+dba | cuhk | in | 66.16 | 56.22 | 31.51 [30.07, 33.00] | 56.05 | 58.75 |
| D+dba | icfg | cross | 37.89 | 4.72 | 1.47 [1.26, 1.72] | 31.23 | 14.94 |
| D+dba | rstp | cross | 48.20 | 21.78 | 11.72 [9.79, 13.82] | 53.81 | 37.74 |
| D+flip | cuhk | in | 67.87 | 44.23 | 24.93 [23.66, 26.18] | 56.37 | 56.12 |
| D+kre | cuhk | in | 67.54 | 46.04 | 25.39 [24.08, 26.67] | 55.15 | 56.03 |
| D+kre | icfg | cross | 38.33 | 2.76 | 0.89 [0.76, 1.04] | 32.14 | 13.05 |
| D+kre | rstp | cross | 50.05 | 16.44 | 9.09 [7.60, 10.76] | 55.31 | 35.85 |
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
| irra_published+aqe | cuhk | in | 72.74 | 59.78 | 33.36 [31.88, 34.83] | 55.80 | 61.40 |
| irra_published+aqe | icfg | in | 64.91 | 12.74 | 4.66 [4.14, 5.21] | 36.61 | 29.76 |
| irra_published+aqe | rstp | in | 60.35 | 34.23 | 21.51 [18.57, 24.51] | 62.85 | 51.07 |
| irra_published+dba | cuhk | in | 71.44 | 62.82 | 33.67 [32.23, 35.09] | 53.60 | 60.79 |
| irra_published+dba | icfg | in | 62.92 | 14.78 | 5.19 [4.64, 5.82] | 35.15 | 29.75 |
| irra_published+dba | rstp | in | 57.90 | 34.96 | 20.96 [18.01, 23.85] | 59.95 | 50.13 |
| irra_published+flip | cuhk | in | 73.44 | 50.83 | 27.34 [26.08, 28.64] | 53.78 | 58.80 |
| irra_published+flip | icfg | in | 63.67 | 8.13 | 3.14 [2.81, 3.51] | 38.59 | 25.13 |
| irra_published+flip | rstp | in | 59.40 | 26.16 | 16.26 [13.94, 18.69] | 62.18 | 48.01 |
| irra_published+kre | cuhk | in | 72.97 | 53.00 | 28.28 [26.94, 29.66] | 53.36 | 58.98 |
| irra_published+kre | icfg | in | 64.83 | 10.65 | 3.80 [3.35, 4.29] | 35.66 | 27.57 |
| irra_published+kre | rstp | in | 59.75 | 26.42 | 16.39 [14.05, 18.86] | 62.05 | 47.71 |
| rde | cuhk | in | 75.83 | 51.42 | 28.68 [27.36, 30.03] | 55.79 | 60.50 |
| rde | icfg | in | 67.69 | 7.85 | 3.02 [2.69, 3.39] | 38.55 | 26.57 |
| rde | rstp | in | 65.00 | 28.06 | 17.89 [15.30, 20.66] | 63.74 | 50.61 |
| rde+aqe | cuhk | in | 74.85 | 60.89 | 35.14 [33.63, 36.63] | 57.70 | 63.59 |
| rde+aqe | icfg | in | 68.29 | 13.01 | 4.83 [4.30, 5.42] | 37.17 | 31.79 |
| rde+aqe | rstp | in | 64.90 | 36.83 | 23.84 [20.60, 27.18] | 64.75 | 54.33 |
| rde+dba | cuhk | in | 74.53 | 63.33 | 35.71 [34.17, 37.22] | 56.38 | 63.47 |
| rde+dba | icfg | in | 66.81 | 14.11 | 5.00 [4.44, 5.60] | 35.42 | 31.13 |
| rde+dba | rstp | in | 64.85 | 37.48 | 23.36 [20.11, 26.72] | 62.32 | 53.71 |
| rde+flip | cuhk | in | 75.81 | 51.88 | 29.27 [27.91, 30.64] | 56.41 | 61.12 |
| rde+flip | icfg | in | 67.62 | 8.03 | 3.16 [2.81, 3.53] | 39.28 | 26.96 |
| rde+flip | rstp | in | 65.45 | 28.40 | 18.27 [15.66, 21.12] | 64.33 | 51.00 |
| rde+kre | cuhk | in | 75.63 | 52.70 | 29.32 [27.96, 30.71] | 55.64 | 60.75 |
| rde+kre | icfg | in | 67.92 | 9.07 | 3.33 [2.94, 3.74] | 36.68 | 27.75 |
| rde+kre | rstp | in | 65.40 | 28.62 | 18.22 [15.58, 21.00] | 63.67 | 50.73 |
| tbps_clip | cuhk | in | 73.54 | 49.25 | 26.11 [24.81, 27.40] | 53.01 | 56.36 |
| tbps_clip | icfg | in | 65.05 | 7.84 | 3.06 [2.68, 3.46] | 39.02 | 26.36 |
| tbps_clip | rstp | in | 59.65 | 25.87 | 15.60 [13.22, 18.09] | 60.32 | 46.57 |
| tbps_clip+aqe | cuhk | in | 70.45 | 57.10 | 31.62 [30.15, 33.08] | 55.38 | 58.85 |
| tbps_clip+aqe | icfg | in | 65.47 | 12.46 | 5.15 [4.53, 5.79] | 41.34 | 32.04 |
| tbps_clip+aqe | rstp | in | 58.90 | 34.69 | 21.23 [18.29, 24.19] | 61.19 | 49.78 |
| tbps_clip+dba | cuhk | in | 66.24 | 59.51 | 31.46 [30.07, 32.84] | 52.85 | 56.77 |
| tbps_clip+dba | icfg | in | 63.85 | 16.16 | 5.68 [5.07, 6.35] | 35.15 | 31.37 |
| tbps_clip+dba | rstp | in | 55.90 | 36.31 | 20.57 [17.51, 23.57] | 56.66 | 46.74 |
| tbps_clip+flip | cuhk | in | 73.47 | 49.82 | 26.76 [25.43, 28.08] | 53.72 | 57.10 |
| tbps_clip+flip | icfg | in | 65.37 | 8.07 | 3.19 [2.80, 3.60] | 39.54 | 26.81 |
| tbps_clip+flip | rstp | in | 60.10 | 26.23 | 15.91 [13.55, 18.34] | 60.66 | 46.95 |
| tbps_clip+kre | cuhk | in | 58.50 | 48.04 | 26.51 [25.27, 27.79] | 55.20 | 53.46 |
| tbps_clip+kre | icfg | in | 62.25 | 15.60 | 5.93 [5.25, 6.69] | 38.02 | 32.41 |
| tbps_clip+kre | rstp | in | 49.45 | 33.15 | 20.05 [17.24, 22.75] | 60.48 | 45.82 |
| tbps_clip_simplified | cuhk | in | 72.66 | 48.81 | 25.29 [24.06, 26.55] | 51.82 | 55.54 |
| tbps_clip_simplified | icfg | in | 64.52 | 8.20 | 3.04 [2.67, 3.43] | 37.13 | 25.79 |
| tbps_clip_simplified | rstp | in | 62.10 | 25.86 | 15.38 [13.03, 17.85] | 59.46 | 46.45 |
| tbps_clip_simplified+aqe | cuhk | in | 70.61 | 56.83 | 30.45 [29.08, 31.84] | 53.58 | 57.67 |
| tbps_clip_simplified+aqe | icfg | in | 65.34 | 14.52 | 5.48 [4.87, 6.10] | 37.72 | 31.29 |
| tbps_clip_simplified+aqe | rstp | in | 59.75 | 35.72 | 21.19 [18.31, 24.12] | 59.33 | 49.65 |
| tbps_clip_simplified+dba | cuhk | in | 64.88 | 58.58 | 30.09 [28.74, 31.44] | 51.36 | 54.93 |
| tbps_clip_simplified+dba | icfg | in | 64.34 | 16.08 | 5.45 [4.83, 6.11] | 33.93 | 30.46 |
| tbps_clip_simplified+dba | rstp | in | 57.85 | 38.57 | 20.93 [17.98, 23.99] | 54.27 | 47.73 |
| tbps_clip_simplified+flip | cuhk | in | 72.76 | 49.24 | 26.06 [24.81, 27.35] | 52.93 | 56.25 |
| tbps_clip_simplified+flip | icfg | in | 65.00 | 8.46 | 3.19 [2.80, 3.58] | 37.68 | 26.30 |
| tbps_clip_simplified+flip | rstp | in | 61.70 | 26.32 | 15.74 [13.35, 18.25] | 59.78 | 46.87 |
| tbps_clip_simplified+kre | cuhk | in | 57.67 | 47.21 | 25.28 [24.10, 26.51] | 53.55 | 51.78 |
| tbps_clip_simplified+kre | icfg | in | 62.36 | 17.77 | 6.20 [5.50, 6.94] | 34.89 | 31.61 |
| tbps_clip_simplified+kre | rstp | in | 50.40 | 33.61 | 19.76 [17.09, 22.33] | 58.79 | 45.96 |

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
| IRRA_PK_s0 | IRRA_PKA_s0 | cuhk | 7.58 [7.11, 8.05] | 1.04 [0.26, 1.82] | True |
| IRRA_PK_s1 | IRRA_PKA_s1 | cuhk | 7.35 [6.87, 7.82] | 0.54 [-0.19, 1.28] | True |
| IRRA_PK_s2 | IRRA_PKA_s2 | cuhk | 7.09 [6.60, 7.59] | 0.13 [-0.69, 0.94] | True |
| D | D+flip | cuhk | 0.49 [0.41, 0.57] | 0.34 [-0.10, 0.79] | True |
| D | D+dba | cuhk | 7.07 [6.66, 7.47] | -1.36 [-2.18, -0.58] | False |
| D | D+dba | icfg | 0.74 [0.61, 0.91] | 0.76 [0.21, 1.30] | True |
| D | D+dba | rstp | 3.11 [2.45, 3.82] | -0.80 [-2.85, 1.40] | True |
| D | D+aqe | cuhk | 6.22 [5.82, 6.61] | -0.41 [-1.19, 0.34] | True |
| D | D+aqe | icfg | 0.48 [0.37, 0.60] | 1.52 [1.09, 1.99] | True |
| D | D+aqe | rstp | 2.11 [1.56, 2.69] | 0.40 [-1.55, 2.25] | True |
| D | D+kre | cuhk | 0.95 [0.80, 1.12] | 0.02 [-0.54, 0.58] | True |
| D | D+kre | icfg | 0.16 [0.11, 0.21] | 1.19 [0.65, 1.75] | True |
| D | D+kre | rstp | 0.48 [0.30, 0.68] | 1.05 [-0.20, 2.30] | True |
| irra_published | irra_published+flip | cuhk | 0.57 [0.48, 0.66] | 0.28 [-0.16, 0.73] | True |
| irra_published | irra_published+flip | icfg | 0.12 [0.10, 0.15] | 0.22 [-0.05, 0.51] | True |
| irra_published | irra_published+flip | rstp | 0.36 [0.21, 0.54] | -0.75 [-2.00, 0.45] | True |
| irra_published | irra_published+dba | cuhk | 6.90 [6.51, 7.29] | -1.72 [-2.55, -0.92] | False |
| irra_published | irra_published+dba | icfg | 2.18 [1.93, 2.45] | -0.53 [-1.03, -0.03] | True |
| irra_published | irra_published+dba | rstp | 5.06 [4.17, 5.91] | -2.25 [-3.95, -0.60] | False |
| irra_published | irra_published+aqe | cuhk | 6.59 [6.22, 6.97] | -0.42 [-1.17, 0.24] | True |
| irra_published | irra_published+aqe | icfg | 1.65 [1.43, 1.88] | 1.46 [1.04, 1.89] | True |
| irra_published | irra_published+aqe | rstp | 5.61 [4.67, 6.52] | 0.20 [-1.45, 1.80] | True |
| irra_published | irra_published+kre | cuhk | 1.52 [1.33, 1.72] | -0.19 [-0.76, 0.36] | True |
| irra_published | irra_published+kre | icfg | 0.78 [0.65, 0.93] | 1.38 [0.93, 1.84] | True |
| irra_published | irra_published+kre | rstp | 0.49 [0.30, 0.70] | -0.40 [-1.25, 0.45] | True |
| rde | rde+flip | cuhk | 0.58 [0.49, 0.68] | -0.02 [-0.43, 0.40] | True |
| rde | rde+flip | icfg | 0.13 [0.10, 0.16] | -0.07 [-0.33, 0.20] | True |
| rde | rde+flip | rstp | 0.38 [0.23, 0.56] | 0.45 [-0.45, 1.30] | True |
| rde | rde+dba | cuhk | 7.02 [6.64, 7.40] | -1.30 [-1.98, -0.59] | False |
| rde | rde+dba | icfg | 1.97 [1.72, 2.24] | -0.88 [-1.34, -0.44] | True |
| rde | rde+dba | rstp | 5.47 [4.60, 6.33] | -0.15 [-1.60, 1.35] | True |
| rde | rde+aqe | cuhk | 6.45 [6.11, 6.81] | -0.97 [-1.58, -0.36] | True |
| rde | rde+aqe | icfg | 1.81 [1.58, 2.07] | 0.60 [0.24, 0.95] | True |
| rde | rde+aqe | rstp | 5.96 [5.12, 6.82] | -0.10 [-1.35, 1.20] | True |
| rde | rde+kre | cuhk | 0.64 [0.53, 0.76] | -0.19 [-0.62, 0.24] | True |
| rde | rde+kre | icfg | 0.30 [0.25, 0.36] | 0.22 [-0.14, 0.58] | True |
| rde | rde+kre | rstp | 0.33 [0.18, 0.50] | 0.40 [-0.50, 1.30] | True |
| tbps_clip | tbps_clip+flip | cuhk | 0.65 [0.56, 0.76] | -0.06 [-0.50, 0.38] | True |
| tbps_clip | tbps_clip+flip | icfg | 0.13 [0.10, 0.16] | 0.32 [0.04, 0.61] | True |
| tbps_clip | tbps_clip+flip | rstp | 0.31 [0.15, 0.49] | 0.45 [-0.40, 1.40] | True |
| tbps_clip | tbps_clip+dba | cuhk | 5.35 [4.87, 5.82] | -7.29 [-8.43, -6.12] | False |
| tbps_clip | tbps_clip+dba | icfg | 2.62 [2.32, 2.95] | -1.20 [-1.74, -0.69] | False |
| tbps_clip | tbps_clip+dba | rstp | 4.96 [3.86, 6.08] | -3.75 [-6.40, -1.00] | False |
| tbps_clip | tbps_clip+aqe | cuhk | 5.51 [5.16, 5.89] | -3.09 [-3.93, -2.26] | False |
| tbps_clip | tbps_clip+aqe | icfg | 2.09 [1.80, 2.40] | 0.42 [-0.02, 0.88] | True |
| tbps_clip | tbps_clip+aqe | rstp | 5.62 [4.70, 6.56] | -0.75 [-2.75, 1.25] | True |
| tbps_clip | tbps_clip+kre | cuhk | 0.41 [-0.21, 1.05] | -15.04 [-16.38, -13.66] | False |
| tbps_clip | tbps_clip+kre | icfg | 2.87 [2.50, 3.29] | -2.80 [-3.45, -2.18] | False |
| tbps_clip | tbps_clip+kre | rstp | 4.44 [3.41, 5.47] | -10.20 [-12.85, -7.35] | False |
| tbps_clip_simplified | tbps_clip_simplified+flip | cuhk | 0.77 [0.66, 0.87] | 0.10 [-0.40, 0.58] | True |
| tbps_clip_simplified | tbps_clip_simplified+flip | icfg | 0.14 [0.11, 0.18] | 0.48 [0.18, 0.78] | True |
| tbps_clip_simplified | tbps_clip_simplified+flip | rstp | 0.36 [0.18, 0.57] | -0.40 [-1.45, 0.65] | True |
| tbps_clip_simplified | tbps_clip_simplified+dba | cuhk | 4.79 [4.32, 5.29] | -7.78 [-8.93, -6.65] | False |
| tbps_clip_simplified | tbps_clip_simplified+dba | icfg | 2.41 [2.12, 2.73] | -0.18 [-0.64, 0.29] | True |
| tbps_clip_simplified | tbps_clip_simplified+dba | rstp | 5.55 [4.37, 6.69] | -4.25 [-6.75, -1.75] | False |
| tbps_clip_simplified | tbps_clip_simplified+aqe | cuhk | 5.16 [4.83, 5.49] | -2.05 [-2.94, -1.18] | False |
| tbps_clip_simplified | tbps_clip_simplified+aqe | icfg | 2.43 [2.16, 2.73] | 0.82 [0.37, 1.26] | True |
| tbps_clip_simplified | tbps_clip_simplified+aqe | rstp | 5.81 [5.04, 6.61] | -2.35 [-4.40, -0.45] | False |
| tbps_clip_simplified | tbps_clip_simplified+kre | cuhk | -0.01 [-0.60, 0.59] | -14.99 [-16.32, -13.71] | False |
| tbps_clip_simplified | tbps_clip_simplified+kre | icfg | 3.15 [2.78, 3.57] | -2.15 [-2.75, -1.52] | False |
| tbps_clip_simplified | tbps_clip_simplified+kre | rstp | 4.38 [3.36, 5.42] | -11.70 [-14.60, -9.05] | False |

## G4: C1 transfer (d mINP of single cells; OOF needs > +0.34, matched NOMAD >= 0)

| base | new | bench | cell | mINP base | mINP new | d mINP [95% CI] | pass (point) | pass (CI) |
|---|---|---|---|---|---|---|---|---|
| IRRA_PK_s0 | IRRA_C1_s0 | cuhk | oof_ogor_l00_one_per_id | 45.49 | 45.74 | +0.24 [+0.10, +0.38] | False | False |
| IRRA_PK_s0 | IRRA_C1_s0 | nomad | nomad_vis010_040 | 3.44 | 3.39 | -0.05 [-0.27, +0.07] | False | False |
| IRRA_PK_s0 | IRRA_C1_s0 | nomad | nomad_vis050_060 | 5.87 | 5.91 | +0.04 [-0.16, +0.24] | True | False |
| IRRA_PK_s0 | IRRA_C1_s0 | nomad | nomad_vis070_080 | 9.59 | 9.71 | +0.12 [-0.32, +0.57] | True | False |
| IRRA_PK_s0 | IRRA_C1_s0 | nomad | nomad_vis090_100 | 15.12 | 15.26 | +0.14 [-0.60, +0.87] | True | False |
| IRRA_PK_s1 | IRRA_C1_s1 | cuhk | oof_ogor_l00_one_per_id | 45.79 | 46.09 | +0.30 [+0.16, +0.44] | False | False |
| IRRA_PK_s1 | IRRA_C1_s1 | nomad | nomad_vis010_040 | 3.24 | 3.27 | +0.04 [-0.01, +0.08] | True | False |
| IRRA_PK_s1 | IRRA_C1_s1 | nomad | nomad_vis050_060 | 6.53 | 6.68 | +0.15 [-0.26, +0.61] | True | False |
| IRRA_PK_s1 | IRRA_C1_s1 | nomad | nomad_vis070_080 | 11.60 | 11.49 | -0.10 [-0.80, +0.51] | False | False |
| IRRA_PK_s1 | IRRA_C1_s1 | nomad | nomad_vis090_100 | 15.21 | 15.21 | +0.00 [-1.12, +0.94] | True | False |
| IRRA_PK_s2 | IRRA_C1_s2 | cuhk | oof_ogor_l00_one_per_id | 45.83 | 45.99 | +0.17 [+0.04, +0.29] | False | False |
| IRRA_PK_s2 | IRRA_C1_s2 | nomad | nomad_vis010_040 | 3.92 | 3.98 | +0.06 [+0.01, +0.12] | True | True |
| IRRA_PK_s2 | IRRA_C1_s2 | nomad | nomad_vis050_060 | 5.77 | 6.01 | +0.23 [-0.10, +0.59] | True | False |
| IRRA_PK_s2 | IRRA_C1_s2 | nomad | nomad_vis070_080 | 10.34 | 10.73 | +0.39 [-0.48, +1.68] | True | False |
| IRRA_PK_s2 | IRRA_C1_s2 | nomad | nomad_vis090_100 | 14.94 | 15.04 | +0.10 [-0.27, +0.48] | True | False |
| IRRA_PKA_s0 | IRRA_C1A_s0 | cuhk | oof_ogor_l00_one_per_id | 44.46 | 44.90 | +0.44 [+0.31, +0.58] | True | False |
| IRRA_PKA_s0 | IRRA_C1A_s0 | nomad | nomad_vis010_040 | 3.00 | 3.05 | +0.05 [-0.01, +0.12] | True | False |
| IRRA_PKA_s0 | IRRA_C1A_s0 | nomad | nomad_vis050_060 | 5.36 | 5.43 | +0.08 [-0.28, +0.35] | True | False |
| IRRA_PKA_s0 | IRRA_C1A_s0 | nomad | nomad_vis070_080 | 10.01 | 10.06 | +0.04 [-0.24, +0.25] | True | False |
| IRRA_PKA_s0 | IRRA_C1A_s0 | nomad | nomad_vis090_100 | 13.69 | 13.09 | -0.61 [-1.88, +0.22] | False | False |
| IRRA_PKA_s1 | IRRA_C1A_s1 | cuhk | oof_ogor_l00_one_per_id | 44.62 | 44.99 | +0.37 [+0.24, +0.51] | True | False |
| IRRA_PKA_s1 | IRRA_C1A_s1 | nomad | nomad_vis010_040 | 3.09 | 3.20 | +0.12 [+0.01, +0.27] | True | True |
| IRRA_PKA_s1 | IRRA_C1A_s1 | nomad | nomad_vis050_060 | 5.22 | 5.57 | +0.34 [+0.14, +0.57] | True | True |
| IRRA_PKA_s1 | IRRA_C1A_s1 | nomad | nomad_vis070_080 | 11.03 | 11.13 | +0.10 [-0.35, +0.56] | True | False |
| IRRA_PKA_s1 | IRRA_C1A_s1 | nomad | nomad_vis090_100 | 14.80 | 15.05 | +0.25 [-0.30, +0.97] | True | False |
| IRRA_PKA_s2 | IRRA_C1A_s2 | cuhk | oof_ogor_l00_one_per_id | 45.08 | 45.44 | +0.36 [+0.19, +0.53] | True | False |
| IRRA_PKA_s2 | IRRA_C1A_s2 | nomad | nomad_vis010_040 | 3.60 | 3.60 | -0.01 [-0.20, +0.13] | False | False |
| IRRA_PKA_s2 | IRRA_C1A_s2 | nomad | nomad_vis050_060 | 4.93 | 5.16 | +0.24 [+0.07, +0.42] | True | True |
| IRRA_PKA_s2 | IRRA_C1A_s2 | nomad | nomad_vis070_080 | 10.03 | 10.38 | +0.35 [+0.11, +0.60] | True | True |
| IRRA_PKA_s2 | IRRA_C1A_s2 | nomad | nomad_vis090_100 | 13.76 | 13.77 | +0.01 [-0.60, +0.64] | True | False |
| IRRA_PK_s0 | IRRA_PKA_s0 | cuhk | oof_ogor_l00_one_per_id | 45.49 | 44.46 | -1.04 [-1.58, -0.53] | False | False |
| IRRA_PK_s0 | IRRA_PKA_s0 | nomad | nomad_vis010_040 | 3.44 | 3.00 | -0.44 [-1.28, +0.05] | False | False |
| IRRA_PK_s0 | IRRA_PKA_s0 | nomad | nomad_vis050_060 | 5.87 | 5.36 | -0.52 [-1.32, +0.54] | False | False |
| IRRA_PK_s0 | IRRA_PKA_s0 | nomad | nomad_vis070_080 | 9.59 | 10.01 | +0.42 [-1.11, +2.23] | True | False |
| IRRA_PK_s0 | IRRA_PKA_s0 | nomad | nomad_vis090_100 | 15.12 | 13.69 | -1.43 [-3.95, +1.09] | False | False |
| IRRA_PK_s1 | IRRA_PKA_s1 | cuhk | oof_ogor_l00_one_per_id | 45.79 | 44.62 | -1.17 [-1.64, -0.70] | False | False |
| IRRA_PK_s1 | IRRA_PKA_s1 | nomad | nomad_vis010_040 | 3.24 | 3.09 | -0.15 [-0.56, +0.25] | False | False |
| IRRA_PK_s1 | IRRA_PKA_s1 | nomad | nomad_vis050_060 | 6.53 | 5.22 | -1.31 [-2.34, -0.48] | False | False |
| IRRA_PK_s1 | IRRA_PKA_s1 | nomad | nomad_vis070_080 | 11.60 | 11.03 | -0.57 [-1.50, +0.40] | False | False |
| IRRA_PK_s1 | IRRA_PKA_s1 | nomad | nomad_vis090_100 | 15.21 | 14.80 | -0.41 [-3.27, +2.50] | False | False |
| IRRA_PK_s2 | IRRA_PKA_s2 | cuhk | oof_ogor_l00_one_per_id | 45.83 | 45.08 | -0.75 [-1.24, -0.26] | False | False |
| IRRA_PK_s2 | IRRA_PKA_s2 | nomad | nomad_vis010_040 | 3.92 | 3.60 | -0.32 [-1.54, +0.52] | False | False |
| IRRA_PK_s2 | IRRA_PKA_s2 | nomad | nomad_vis050_060 | 5.77 | 4.93 | -0.85 [-1.56, -0.20] | False | False |
| IRRA_PK_s2 | IRRA_PKA_s2 | nomad | nomad_vis070_080 | 10.34 | 10.03 | -0.31 [-2.04, +1.60] | False | False |
| IRRA_PK_s2 | IRRA_PKA_s2 | nomad | nomad_vis090_100 | 14.94 | 13.76 | -1.18 [-3.69, +1.13] | False | False |

## Remedy transfer (exploratory, not pre-registered): d mINP on OOF / matched NOMAD

| base | new | bench | cell | mINP base | mINP new | d mINP [95% CI] |
|---|---|---|---|---|---|---|
| D | D+flip | cuhk | oof_ogor_l00_one_per_id | 34.51 | 35.03 | +0.52 [+0.32, +0.74] |
| D | D+flip | nomad | nomad_vis010_040 | 3.40 | 3.45 | +0.05 [-0.04, +0.15] |
| D | D+flip | nomad | nomad_vis050_060 | 5.72 | 5.69 | -0.03 [-0.31, +0.25] |
| D | D+flip | nomad | nomad_vis070_080 | 8.42 | 8.34 | -0.08 [-0.42, +0.24] |
| D | D+flip | nomad | nomad_vis090_100 | 14.30 | 14.21 | -0.09 [-0.84, +0.63] |
| D | D+dba | cuhk | oof_ogor_l00_one_per_id | 34.51 | 44.15 | +9.64 [+8.89, +10.37] |
| D | D+dba | nomad | nomad_vis010_040 | 3.40 | 4.21 | +0.81 [+0.41, +1.25] |
| D | D+dba | nomad | nomad_vis050_060 | 5.72 | 7.93 | +2.21 [+0.70, +3.94] |
| D | D+dba | nomad | nomad_vis070_080 | 8.42 | 14.80 | +6.38 [+3.96, +9.24] |
| D | D+dba | nomad | nomad_vis090_100 | 14.30 | 21.11 | +6.81 [+3.76, +10.37] |
| D | D+aqe | cuhk | oof_ogor_l00_one_per_id | 34.51 | 42.50 | +7.99 [+7.38, +8.58] |
| D | D+aqe | nomad | nomad_vis010_040 | 3.40 | 4.00 | +0.60 [+0.18, +1.10] |
| D | D+aqe | nomad | nomad_vis050_060 | 5.72 | 8.62 | +2.91 [+1.01, +5.13] |
| D | D+aqe | nomad | nomad_vis070_080 | 8.42 | 17.54 | +9.12 [+5.76, +12.76] |
| D | D+aqe | nomad | nomad_vis090_100 | 14.30 | 23.78 | +9.48 [+6.28, +13.20] |
| D | D+kre | cuhk | oof_ogor_l00_one_per_id | 34.51 | 35.08 | +0.57 [+0.34, +0.81] |
| D | D+kre | nomad | nomad_vis010_040 | 3.40 | 3.43 | +0.03 [+0.00, +0.08] |
| D | D+kre | nomad | nomad_vis050_060 | 5.72 | 5.60 | -0.12 [-0.63, +0.38] |
| D | D+kre | nomad | nomad_vis070_080 | 8.42 | 9.55 | +1.13 [+0.21, +2.32] |
| D | D+kre | nomad | nomad_vis090_100 | 14.30 | 15.55 | +1.25 [-0.48, +3.34] |
| irra_published | irra_published+flip | cuhk | oof_ogor_l00_one_per_id | 40.40 | 40.96 | +0.57 [+0.37, +0.78] |
| irra_published | irra_published+flip | icfg | oof_ogor_l00_one_per_id | 7.02 | 7.17 | +0.16 [+0.10, +0.22] |
| irra_published | irra_published+flip | rstp | oof_ogor_l00_one_per_id | 22.73 | 23.52 | +0.78 [+0.34, +1.24] |
| irra_published | irra_published+flip | rstp | oof_ogor_l25 | 18.04 | 18.62 | +0.58 [+0.23, +0.96] |
| irra_published | irra_published+flip | rstp | oof_ogor_l50 | 11.84 | 12.23 | +0.39 [+0.10, +0.69] |
| irra_published | irra_published+flip | rstp | oof_ogor_l70 | 7.93 | 8.26 | +0.33 [+0.01, +0.67] |
| irra_published | irra_published+flip | nomad | nomad_vis010_040 | 3.27 | 3.41 | +0.14 [-0.03, +0.36] |
| irra_published | irra_published+flip | nomad | nomad_vis050_060 | 5.81 | 5.59 | -0.23 [-1.07, +0.38] |
| irra_published | irra_published+flip | nomad | nomad_vis070_080 | 9.35 | 9.87 | +0.52 [+0.04, +1.11] |
| irra_published | irra_published+flip | nomad | nomad_vis090_100 | 14.15 | 14.34 | +0.18 [-0.82, +1.10] |
| irra_published | irra_published+dba | cuhk | oof_ogor_l00_one_per_id | 40.40 | 51.10 | +10.70 [+9.93, +11.51] |
| irra_published | irra_published+dba | icfg | oof_ogor_l00_one_per_id | 7.02 | 13.09 | +6.07 [+5.44, +6.71] |
| irra_published | irra_published+dba | rstp | oof_ogor_l00_one_per_id | 22.73 | 30.83 | +8.10 [+6.70, +9.59] |
| irra_published | irra_published+dba | rstp | oof_ogor_l25 | 18.04 | 23.84 | +5.80 [+4.46, +7.21] |
| irra_published | irra_published+dba | rstp | oof_ogor_l50 | 11.84 | 13.85 | +2.01 [+1.09, +2.92] |
| irra_published | irra_published+dba | rstp | oof_ogor_l70 | 7.93 | 7.90 | -0.03 [-0.63, +0.60] |
| irra_published | irra_published+dba | nomad | nomad_vis010_040 | 3.27 | 4.51 | +1.24 [+0.25, +2.48] |
| irra_published | irra_published+dba | nomad | nomad_vis050_060 | 5.81 | 8.24 | +2.43 [+1.18, +3.94] |
| irra_published | irra_published+dba | nomad | nomad_vis070_080 | 9.35 | 15.79 | +6.45 [+4.30, +8.77] |
| irra_published | irra_published+dba | nomad | nomad_vis090_100 | 14.15 | 20.64 | +6.49 [+3.00, +10.20] |
| irra_published | irra_published+aqe | cuhk | oof_ogor_l00_one_per_id | 40.40 | 48.70 | +8.30 [+7.73, +8.88] |
| irra_published | irra_published+aqe | icfg | oof_ogor_l00_one_per_id | 7.02 | 11.19 | +4.17 [+3.72, +4.67] |
| irra_published | irra_published+aqe | rstp | oof_ogor_l00_one_per_id | 22.73 | 30.17 | +7.44 [+6.11, +8.69] |
| irra_published | irra_published+aqe | rstp | oof_ogor_l25 | 18.04 | 24.55 | +6.51 [+5.33, +7.74] |
| irra_published | irra_published+aqe | rstp | oof_ogor_l50 | 11.84 | 15.32 | +3.48 [+2.54, +4.53] |
| irra_published | irra_published+aqe | rstp | oof_ogor_l70 | 7.93 | 10.11 | +2.18 [+1.45, +3.00] |
| irra_published | irra_published+aqe | nomad | nomad_vis010_040 | 3.27 | 4.93 | +1.66 [+0.53, +3.10] |
| irra_published | irra_published+aqe | nomad | nomad_vis050_060 | 5.81 | 8.18 | +2.36 [+1.34, +3.56] |
| irra_published | irra_published+aqe | nomad | nomad_vis070_080 | 9.35 | 17.63 | +8.29 [+5.39, +11.43] |
| irra_published | irra_published+aqe | nomad | nomad_vis090_100 | 14.15 | 20.44 | +6.29 [+2.98, +9.77] |
| irra_published | irra_published+kre | cuhk | oof_ogor_l00_one_per_id | 40.40 | 41.37 | +0.97 [+0.66, +1.27] |
| irra_published | irra_published+kre | icfg | oof_ogor_l00_one_per_id | 7.02 | 9.23 | +2.21 [+1.90, +2.56] |
| irra_published | irra_published+kre | rstp | oof_ogor_l00_one_per_id | 22.73 | 23.38 | +0.65 [+0.30, +0.99] |
| irra_published | irra_published+kre | rstp | oof_ogor_l25 | 18.04 | 18.34 | +0.30 [+0.08, +0.56] |
| irra_published | irra_published+kre | rstp | oof_ogor_l50 | 11.84 | 11.98 | +0.14 [+0.04, +0.27] |
| irra_published | irra_published+kre | rstp | oof_ogor_l70 | 7.93 | 7.93 | -0.00 [-0.10, +0.09] |
| irra_published | irra_published+kre | nomad | nomad_vis010_040 | 3.27 | 3.64 | +0.38 [-0.03, +1.09] |
| irra_published | irra_published+kre | nomad | nomad_vis050_060 | 5.81 | 6.26 | +0.44 [+0.07, +0.96] |
| irra_published | irra_published+kre | nomad | nomad_vis070_080 | 9.35 | 10.27 | +0.92 [+0.21, +1.84] |
| irra_published | irra_published+kre | nomad | nomad_vis090_100 | 14.15 | 14.90 | +0.75 [-2.18, +3.31] |
| rde | rde+flip | cuhk | oof_ogor_l00_one_per_id | 42.21 | 42.65 | +0.44 [+0.24, +0.65] |
| rde | rde+flip | icfg | oof_ogor_l00_one_per_id | 6.99 | 7.13 | +0.14 [+0.09, +0.19] |
| rde | rde+flip | rstp | oof_ogor_l00_one_per_id | 25.74 | 25.93 | +0.19 [-0.11, +0.47] |
| rde | rde+flip | rstp | oof_ogor_l25 | 20.74 | 21.11 | +0.36 [+0.04, +0.74] |
| rde | rde+flip | rstp | oof_ogor_l50 | 13.77 | 13.82 | +0.05 [-0.28, +0.39] |
| rde | rde+flip | rstp | oof_ogor_l70 | 9.89 | 9.96 | +0.07 [-0.17, +0.35] |
| rde | rde+flip | nomad | nomad_vis010_040 | 3.05 | 3.24 | +0.19 [+0.00, +0.46] |
| rde | rde+flip | nomad | nomad_vis050_060 | 5.10 | 5.07 | -0.03 [-0.24, +0.17] |
| rde | rde+flip | nomad | nomad_vis070_080 | 8.72 | 8.96 | +0.24 [-0.20, +0.69] |
| rde | rde+flip | nomad | nomad_vis090_100 | 16.52 | 17.45 | +0.94 [-0.09, +2.05] |
| rde | rde+dba | cuhk | oof_ogor_l00_one_per_id | 42.21 | 52.58 | +10.37 [+9.67, +11.11] |
| rde | rde+dba | icfg | oof_ogor_l00_one_per_id | 6.99 | 12.56 | +5.57 [+5.00, +6.16] |
| rde | rde+dba | rstp | oof_ogor_l00_one_per_id | 25.74 | 33.42 | +7.68 [+6.36, +8.99] |
| rde | rde+dba | rstp | oof_ogor_l25 | 20.74 | 26.03 | +5.29 [+4.06, +6.60] |
| rde | rde+dba | rstp | oof_ogor_l50 | 13.77 | 16.43 | +2.66 [+1.53, +3.87] |
| rde | rde+dba | rstp | oof_ogor_l70 | 9.89 | 10.95 | +1.05 [+0.38, +1.77] |
| rde | rde+dba | nomad | nomad_vis010_040 | 3.05 | 3.27 | +0.22 [-0.02, +0.52] |
| rde | rde+dba | nomad | nomad_vis050_060 | 5.10 | 6.39 | +1.30 [+0.37, +2.36] |
| rde | rde+dba | nomad | nomad_vis070_080 | 8.72 | 15.47 | +6.75 [+4.48, +9.40] |
| rde | rde+dba | nomad | nomad_vis090_100 | 16.52 | 23.17 | +6.65 [+4.05, +9.69] |
| rde | rde+aqe | cuhk | oof_ogor_l00_one_per_id | 42.21 | 50.73 | +8.52 [+7.96, +9.05] |
| rde | rde+aqe | icfg | oof_ogor_l00_one_per_id | 6.99 | 11.59 | +4.60 [+4.10, +5.11] |
| rde | rde+aqe | rstp | oof_ogor_l00_one_per_id | 25.74 | 33.43 | +7.69 [+6.47, +8.87] |
| rde | rde+aqe | rstp | oof_ogor_l25 | 20.74 | 27.91 | +7.17 [+5.98, +8.39] |
| rde | rde+aqe | rstp | oof_ogor_l50 | 13.77 | 18.08 | +4.31 [+3.30, +5.39] |
| rde | rde+aqe | rstp | oof_ogor_l70 | 9.89 | 12.51 | +2.61 [+1.84, +3.44] |
| rde | rde+aqe | nomad | nomad_vis010_040 | 3.05 | 3.90 | +0.85 [+0.32, +1.55] |
| rde | rde+aqe | nomad | nomad_vis050_060 | 5.10 | 7.51 | +2.42 [+1.26, +3.77] |
| rde | rde+aqe | nomad | nomad_vis070_080 | 8.72 | 17.94 | +9.22 [+6.19, +12.54] |
| rde | rde+aqe | nomad | nomad_vis090_100 | 16.52 | 24.22 | +7.70 [+3.99, +11.62] |
| rde | rde+kre | cuhk | oof_ogor_l00_one_per_id | 42.21 | 42.62 | +0.41 [+0.21, +0.62] |
| rde | rde+kre | icfg | oof_ogor_l00_one_per_id | 6.99 | 7.97 | +0.98 [+0.82, +1.15] |
| rde | rde+kre | rstp | oof_ogor_l00_one_per_id | 25.74 | 26.06 | +0.32 [-0.09, +0.69] |
| rde | rde+kre | rstp | oof_ogor_l25 | 20.74 | 20.80 | +0.06 [-0.12, +0.22] |
| rde | rde+kre | rstp | oof_ogor_l50 | 13.77 | 13.85 | +0.08 [-0.02, +0.21] |
| rde | rde+kre | rstp | oof_ogor_l70 | 9.89 | 9.89 | -0.01 [-0.11, +0.11] |
| rde | rde+kre | nomad | nomad_vis010_040 | 3.05 | 3.09 | +0.04 [-0.03, +0.18] |
| rde | rde+kre | nomad | nomad_vis050_060 | 5.10 | 5.32 | +0.23 [-0.07, +0.60] |
| rde | rde+kre | nomad | nomad_vis070_080 | 8.72 | 9.60 | +0.88 [+0.35, +1.56] |
| rde | rde+kre | nomad | nomad_vis090_100 | 16.52 | 17.86 | +1.34 [-0.02, +3.01] |
| tbps_clip | tbps_clip+flip | cuhk | oof_ogor_l00_one_per_id | 39.26 | 39.83 | +0.57 [+0.30, +0.83] |
| tbps_clip | tbps_clip+flip | icfg | oof_ogor_l00_one_per_id | 6.82 | 7.03 | +0.21 [+0.14, +0.28] |
| tbps_clip | tbps_clip+flip | rstp | oof_ogor_l00_one_per_id | 22.29 | 22.74 | +0.45 [+0.16, +0.77] |
| tbps_clip | tbps_clip+flip | rstp | oof_ogor_l25 | 17.53 | 17.93 | +0.40 [+0.04, +0.78] |
| tbps_clip | tbps_clip+flip | rstp | oof_ogor_l50 | 10.22 | 10.43 | +0.20 [-0.05, +0.47] |
| tbps_clip | tbps_clip+flip | rstp | oof_ogor_l70 | 6.72 | 6.86 | +0.15 [-0.02, +0.33] |
| tbps_clip | tbps_clip+flip | nomad | nomad_vis010_040 | 3.14 | 3.14 | +0.00 [-0.15, +0.19] |
| tbps_clip | tbps_clip+flip | nomad | nomad_vis050_060 | 3.58 | 3.38 | -0.20 [-0.98, +0.30] |
| tbps_clip | tbps_clip+flip | nomad | nomad_vis070_080 | 4.40 | 4.55 | +0.15 [-0.15, +0.59] |
| tbps_clip | tbps_clip+flip | nomad | nomad_vis090_100 | 9.05 | 9.57 | +0.52 [+0.10, +1.06] |
| tbps_clip | tbps_clip+dba | cuhk | oof_ogor_l00_one_per_id | 39.26 | 47.22 | +7.96 [+6.75, +9.22] |
| tbps_clip | tbps_clip+dba | icfg | oof_ogor_l00_one_per_id | 6.82 | 14.09 | +7.27 [+6.52, +8.09] |
| tbps_clip | tbps_clip+dba | rstp | oof_ogor_l00_one_per_id | 22.29 | 31.41 | +9.13 [+7.19, +11.06] |
| tbps_clip | tbps_clip+dba | rstp | oof_ogor_l25 | 17.53 | 22.74 | +5.21 [+3.52, +6.96] |
| tbps_clip | tbps_clip+dba | rstp | oof_ogor_l50 | 10.22 | 10.73 | +0.50 [-0.76, +1.82] |
| tbps_clip | tbps_clip+dba | rstp | oof_ogor_l70 | 6.72 | 6.84 | +0.12 [-0.70, +1.04] |
| tbps_clip | tbps_clip+dba | nomad | nomad_vis010_040 | 3.14 | 4.64 | +1.50 [+0.28, +3.39] |
| tbps_clip | tbps_clip+dba | nomad | nomad_vis050_060 | 3.58 | 4.75 | +1.18 [-0.77, +3.76] |
| tbps_clip | tbps_clip+dba | nomad | nomad_vis070_080 | 4.40 | 5.16 | +0.76 [-0.31, +2.20] |
| tbps_clip | tbps_clip+dba | nomad | nomad_vis090_100 | 9.05 | 14.87 | +5.82 [+1.87, +9.84] |
| tbps_clip | tbps_clip+aqe | cuhk | oof_ogor_l00_one_per_id | 39.26 | 46.48 | +7.22 [+6.62, +7.83] |
| tbps_clip | tbps_clip+aqe | icfg | oof_ogor_l00_one_per_id | 6.82 | 10.79 | +3.97 [+3.42, +4.57] |
| tbps_clip | tbps_clip+aqe | rstp | oof_ogor_l00_one_per_id | 22.29 | 30.53 | +8.25 [+6.88, +9.65] |
| tbps_clip | tbps_clip+aqe | rstp | oof_ogor_l25 | 17.53 | 24.52 | +7.00 [+5.70, +8.34] |
| tbps_clip | tbps_clip+aqe | rstp | oof_ogor_l50 | 10.22 | 13.44 | +3.22 [+1.78, +4.51] |
| tbps_clip | tbps_clip+aqe | rstp | oof_ogor_l70 | 6.72 | 8.22 | +1.50 [+0.66, +2.41] |
| tbps_clip | tbps_clip+aqe | nomad | nomad_vis010_040 | 3.14 | 4.98 | +1.84 [+0.07, +4.28] |
| tbps_clip | tbps_clip+aqe | nomad | nomad_vis050_060 | 3.58 | 4.24 | +0.66 [-0.55, +2.32] |
| tbps_clip | tbps_clip+aqe | nomad | nomad_vis070_080 | 4.40 | 5.35 | +0.95 [-0.88, +3.31] |
| tbps_clip | tbps_clip+aqe | nomad | nomad_vis090_100 | 9.05 | 11.48 | +2.43 [+0.07, +5.46] |
| tbps_clip | tbps_clip+kre | cuhk | oof_ogor_l00_one_per_id | 39.26 | 38.75 | -0.51 [-1.62, +0.64] |
| tbps_clip | tbps_clip+kre | icfg | oof_ogor_l00_one_per_id | 6.82 | 13.34 | +6.53 [+5.78, +7.39] |
| tbps_clip | tbps_clip+kre | rstp | oof_ogor_l00_one_per_id | 22.29 | 29.03 | +6.74 [+5.08, +8.40] |
| tbps_clip | tbps_clip+kre | rstp | oof_ogor_l25 | 17.53 | 23.49 | +5.97 [+4.47, +7.59] |
| tbps_clip | tbps_clip+kre | rstp | oof_ogor_l50 | 10.22 | 11.83 | +1.61 [+0.22, +3.02] |
| tbps_clip | tbps_clip+kre | rstp | oof_ogor_l70 | 6.72 | 7.44 | +0.73 [-0.07, +1.62] |
| tbps_clip | tbps_clip+kre | nomad | nomad_vis010_040 | 3.14 | 4.10 | +0.97 [-1.78, +3.63] |
| tbps_clip | tbps_clip+kre | nomad | nomad_vis050_060 | 3.58 | 4.54 | +0.96 [-0.57, +2.92] |
| tbps_clip | tbps_clip+kre | nomad | nomad_vis070_080 | 4.40 | 4.39 | -0.01 [-3.10, +2.98] |
| tbps_clip | tbps_clip+kre | nomad | nomad_vis090_100 | 9.05 | 12.09 | +3.04 [-0.42, +6.58] |
| tbps_clip_simplified | tbps_clip_simplified+flip | cuhk | oof_ogor_l00_one_per_id | 38.65 | 39.12 | +0.47 [+0.21, +0.72] |
| tbps_clip_simplified | tbps_clip_simplified+flip | icfg | oof_ogor_l00_one_per_id | 7.17 | 7.36 | +0.19 [+0.11, +0.27] |
| tbps_clip_simplified | tbps_clip_simplified+flip | rstp | oof_ogor_l00_one_per_id | 22.40 | 22.89 | +0.48 [+0.12, +0.88] |
| tbps_clip_simplified | tbps_clip_simplified+flip | rstp | oof_ogor_l25 | 17.03 | 17.50 | +0.48 [+0.06, +0.91] |
| tbps_clip_simplified | tbps_clip_simplified+flip | rstp | oof_ogor_l50 | 10.37 | 10.70 | +0.33 [+0.05, +0.62] |
| tbps_clip_simplified | tbps_clip_simplified+flip | rstp | oof_ogor_l70 | 6.58 | 6.79 | +0.21 [-0.03, +0.43] |
| tbps_clip_simplified | tbps_clip_simplified+flip | nomad | nomad_vis010_040 | 2.95 | 3.06 | +0.11 [-0.08, +0.40] |
| tbps_clip_simplified | tbps_clip_simplified+flip | nomad | nomad_vis050_060 | 4.50 | 4.86 | +0.36 [-0.09, +0.94] |
| tbps_clip_simplified | tbps_clip_simplified+flip | nomad | nomad_vis070_080 | 7.55 | 8.82 | +1.27 [+0.33, +2.62] |
| tbps_clip_simplified | tbps_clip_simplified+flip | nomad | nomad_vis090_100 | 14.19 | 14.57 | +0.38 [-0.47, +1.23] |
| tbps_clip_simplified | tbps_clip_simplified+dba | cuhk | oof_ogor_l00_one_per_id | 38.65 | 46.90 | +8.26 [+7.12, +9.40] |
| tbps_clip_simplified | tbps_clip_simplified+dba | icfg | oof_ogor_l00_one_per_id | 7.17 | 13.95 | +6.78 [+6.05, +7.56] |
| tbps_clip_simplified | tbps_clip_simplified+dba | rstp | oof_ogor_l00_one_per_id | 22.40 | 32.19 | +9.79 [+7.75, +11.81] |
| tbps_clip_simplified | tbps_clip_simplified+dba | rstp | oof_ogor_l25 | 17.03 | 23.25 | +6.22 [+4.16, +8.33] |
| tbps_clip_simplified | tbps_clip_simplified+dba | rstp | oof_ogor_l50 | 10.37 | 10.57 | +0.20 [-1.09, +1.57] |
| tbps_clip_simplified | tbps_clip_simplified+dba | rstp | oof_ogor_l70 | 6.58 | 5.67 | -0.91 [-1.97, +0.11] |
| tbps_clip_simplified | tbps_clip_simplified+dba | nomad | nomad_vis010_040 | 2.95 | 3.21 | +0.27 [-1.13, +1.59] |
| tbps_clip_simplified | tbps_clip_simplified+dba | nomad | nomad_vis050_060 | 4.50 | 8.15 | +3.65 [+1.52, +6.19] |
| tbps_clip_simplified | tbps_clip_simplified+dba | nomad | nomad_vis070_080 | 7.55 | 19.45 | +11.90 [+8.05, +16.19] |
| tbps_clip_simplified | tbps_clip_simplified+dba | nomad | nomad_vis090_100 | 14.19 | 25.02 | +10.83 [+5.99, +15.92] |
| tbps_clip_simplified | tbps_clip_simplified+aqe | cuhk | oof_ogor_l00_one_per_id | 38.65 | 45.82 | +7.17 [+6.58, +7.75] |
| tbps_clip_simplified | tbps_clip_simplified+aqe | icfg | oof_ogor_l00_one_per_id | 7.17 | 12.52 | +5.35 [+4.77, +5.95] |
| tbps_clip_simplified | tbps_clip_simplified+aqe | rstp | oof_ogor_l00_one_per_id | 22.40 | 30.89 | +8.49 [+7.13, +9.86] |
| tbps_clip_simplified | tbps_clip_simplified+aqe | rstp | oof_ogor_l25 | 17.03 | 23.64 | +6.61 [+5.41, +7.83] |
| tbps_clip_simplified | tbps_clip_simplified+aqe | rstp | oof_ogor_l50 | 10.37 | 13.66 | +3.29 [+2.37, +4.36] |
| tbps_clip_simplified | tbps_clip_simplified+aqe | rstp | oof_ogor_l70 | 6.58 | 8.49 | +1.91 [+1.19, +2.71] |
| tbps_clip_simplified | tbps_clip_simplified+aqe | nomad | nomad_vis010_040 | 2.95 | 3.88 | +0.94 [-0.57, +2.42] |
| tbps_clip_simplified | tbps_clip_simplified+aqe | nomad | nomad_vis050_060 | 4.50 | 8.41 | +3.90 [+2.00, +6.26] |
| tbps_clip_simplified | tbps_clip_simplified+aqe | nomad | nomad_vis070_080 | 7.55 | 17.36 | +9.80 [+6.53, +13.39] |
| tbps_clip_simplified | tbps_clip_simplified+aqe | nomad | nomad_vis090_100 | 14.19 | 26.33 | +12.14 [+7.11, +17.58] |
| tbps_clip_simplified | tbps_clip_simplified+kre | cuhk | oof_ogor_l00_one_per_id | 38.65 | 38.00 | -0.65 [-1.69, +0.38] |
| tbps_clip_simplified | tbps_clip_simplified+kre | icfg | oof_ogor_l00_one_per_id | 7.17 | 15.19 | +8.02 [+7.11, +8.96] |
| tbps_clip_simplified | tbps_clip_simplified+kre | rstp | oof_ogor_l00_one_per_id | 22.40 | 29.09 | +6.69 [+4.82, +8.47] |
| tbps_clip_simplified | tbps_clip_simplified+kre | rstp | oof_ogor_l25 | 17.03 | 22.90 | +5.87 [+4.22, +7.69] |
| tbps_clip_simplified | tbps_clip_simplified+kre | rstp | oof_ogor_l50 | 10.37 | 12.11 | +1.75 [+0.41, +3.19] |
| tbps_clip_simplified | tbps_clip_simplified+kre | rstp | oof_ogor_l70 | 6.58 | 6.56 | -0.01 [-0.97, +0.91] |
| tbps_clip_simplified | tbps_clip_simplified+kre | nomad | nomad_vis010_040 | 2.95 | 2.77 | -0.18 [-2.52, +1.49] |
| tbps_clip_simplified | tbps_clip_simplified+kre | nomad | nomad_vis050_060 | 4.50 | 8.24 | +3.74 [+1.26, +6.87] |
| tbps_clip_simplified | tbps_clip_simplified+kre | nomad | nomad_vis070_080 | 7.55 | 20.61 | +13.05 [+8.69, +17.93] |
| tbps_clip_simplified | tbps_clip_simplified+kre | nomad | nomad_vis090_100 | 14.19 | 25.95 | +11.76 [+5.76, +18.12] |

## H3: Kendall tau vs matched NOMAD

| bench/metric | tau [95% CI] | models |
|---|---|---|
| cuhk/AUCabs_mINP | -0.07 [-0.38, 0.22] | 17 |
| cuhk/AURC_mINP | -0.22 [-0.41, 0.28] | 17 |
| cuhk/AUCabs_R1 | -0.40 [-0.53, 0.10] | 17 |
| cuhk/clean_R1 | -0.49 [-0.60, 0.10] | 17 |
| icfg/AUCabs_mINP | -0.60 [-1.00, 0.40] | 5 |
| icfg/AURC_mINP | 0.40 [-0.60, 0.80] | 5 |
| icfg/AUCabs_R1 | -0.60 [-0.80, 0.20] | 5 |
| icfg/clean_R1 | -0.60 [-0.80, 0.20] | 5 |
| rstp/AUCabs_mINP | -0.20 [-0.80, 0.20] | 5 |
| rstp/AURC_mINP | -0.20 [-0.60, 0.40] | 5 |
| rstp/AUCabs_R1 | -0.80 [-1.00, 0.00] | 5 |
| rstp/clean_R1 | -0.60 [-1.00, 0.00] | 5 |
