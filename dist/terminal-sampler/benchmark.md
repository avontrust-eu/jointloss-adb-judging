# Shared terminal importance sampler benchmark

4,096 draws across 256 fresh seeds starting at 2026114000.

Relative RMSE in percent. Five targets share each terminal draw set.

| Scenario | Method | Expected loss | Attachment | Exceedance | Stop loss | Exhaustion |
|---|---|---:|---:|---:|---:|---:|
| adb-base | Terminal mixture Sobol | 0.0654787% | 0.060238% | 0.0376648% | 0.0411993% | 0.0594256% |
| adb-base | Terminal plain Sobol | 0.0708573% | 0.231691% | 0.972946% | 0.859552% | 268.436% |
| adb-base | Annual Sobol | 0.336367% | 2.932% | 7.0938% | 9.98836% | 296.214% |
| adb-base | Tuned annual IS | 1.52695% | 5.45694% | 3.84772% | 2.66963% | 20.0905% |
| adb-independent | Terminal mixture Sobol | 0.0677824% | 0.0738472% | 0.0366438% | 0.0461205% | 0.0536409% |
| adb-independent | Terminal plain Sobol | 0.0750186% | 0.37861% | 1.68369% | 1.65223% | 670.126% |
| adb-independent | Annual Sobol | 0.316767% | 4.90703% | 10.8411% | 14.8833% | 670.126% |
| adb-independent | Tuned annual IS | 1.47821% | 6.5094% | 4.78751% | 3.18624% | 39.3863% |
| adb-common-shock | Terminal mixture Sobol | 0.055852% | 0.0541175% | 0.0301404% | 0.0375338% | 0.050036% |
| adb-common-shock | Terminal plain Sobol | 0.0483684% | 0.0793638% | 0.583704% | 0.647898% | 225.303% |
| adb-common-shock | Annual Sobol | 0.315983% | 2.67553% | 5.33406% | 7.00201% | 234.517% |
| adb-common-shock | Tuned annual IS | 1.55353% | 4.78216% | 3.59504% | 2.59178% | 19.2781% |
| adb-rain-stress | Terminal mixture Sobol | 0.067881% | 0.0697824% | 0.0216428% | 0.0480503% | 0.0243653% |
| adb-rain-stress | Terminal plain Sobol | 0.0787571% | 0.169083% | 0.66531% | 0.904449% | 155.172% |
| adb-rain-stress | Annual Sobol | 0.311706% | 2.4715% | 6.73798% | 9.15651% | 198.783% |
| adb-rain-stress | Tuned annual IS | 1.4047% | 4.40131% | 3.92153% | 2.79% | 13.3625% |
| adb-rain-cover | Terminal mixture Sobol | 0.0725964% | 0.0747505% | 0.0515616% | 0.0456322% | 0.0659355% |
| adb-rain-cover | Terminal plain Sobol | 0.0684394% | 0.231691% | 1.60594% | 1.56612% | 268.436% |
| adb-rain-cover | Annual Sobol | 0.346881% | 2.932% | 12.4203% | 12.7099% | 296.214% |
| adb-rain-cover | Tuned annual IS | 1.43305% | 4.27236% | 3.89489% | 2.93005% | 11.3278% |

## Runtime

Warm-process seconds, imports excluded.

| Scenario | Exact total | Proposal setup | Mixture sampling | Mixture total | Bridge setup | Bridge extra | Annual IS tuning |
|---|---:|---:|---:|---:|---:|---:|---:|
| adb-base | 0.00118663 | 0.000197226 | 0.00045641 | 0.00181802 | 0.00317068 | 0.0126977 | 1.36317 |
| adb-independent | 0.000783856 | 0.000137527 | 0.000460656 | 0.00136939 | 0.000569434 | 0.0138493 | 1.37775 |
| adb-common-shock | 0.00084674 | 0.000136766 | 0.000438413 | 0.00140771 | 0.000533632 | 0.0122264 | 1.36558 |
| adb-rain-stress | 0.000642845 | 0.00011983 | 0.000457506 | 0.00120835 | 0.000557126 | 0.0126583 | 1.36421 |
| adb-rain-cover | 0.00113567 | 0.00021333 | 0.00047357 | 0.00179119 | 0.000818779 | 0.0142249 | 1.3436 |

Proposal construction uses exact target means. Direct exact inference remains the operational reference. Terminal draws and annual paths have different costs. Tuned annual IS uses a separate budget per target. Bridge extra time covers conditional annual reconstruction and payoff evaluation. Full seed estimates, source hashes and timings are retained privately; the full JSON is excluded from this snapshot. A new report can be generated locally with `python -m quantassess.terminal_benchmark`.
