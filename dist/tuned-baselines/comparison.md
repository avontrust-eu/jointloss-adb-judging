# Exact-variance baseline comparison

| Scenario | Target | Method | Queries | RMSE |
| --- | --- | --- | ---: | ---: |
| adb-base | Expected loss | Monte Carlo | 1024 | 674524.72 |
| adb-base | Expected loss | Stratified | 1024 | 244598.54 |
| adb-base | Expected loss | Tuned importance sampling | 1024 | 300231.92 |
| adb-base | Expected loss | Scrambled Sobol | 1024 | 101058.66 |
| adb-base | Joint attachment | Monte Carlo | 1024 | 0.0064187855 |
| adb-base | Joint attachment | Stratified | 1024 | 0.0032487509 |
| adb-base | Joint attachment | Tuned importance sampling | 1024 | 0.0048078939 |
| adb-base | Joint attachment | Scrambled Sobol | 1024 | 0.0033691315 |
| adb-base | Loss > $80m | Monte Carlo | 1024 | 0.0034092013 |
| adb-base | Loss > $80m | Stratified | 1024 | 0.0018229071 |
| adb-base | Loss > $80m | Tuned importance sampling | 1024 | 0.00095550014 |
| adb-base | Loss > $80m | Scrambled Sobol | 1024 | 0.0028278511 |
| adb-base | Stop loss > $80m | Monte Carlo | 1024 | 105563.38 |
| adb-base | Stop loss > $80m | Stratified | 1024 | 56970.337 |
| adb-base | Stop loss > $80m | Tuned importance sampling | 1024 | 15270.035 |
| adb-base | Stop loss > $80m | Scrambled Sobol | 1024 | 86304.186 |
| adb-base | Both exhausted | Monte Carlo | 1024 | 0.00017575742 |
| adb-base | Both exhausted | Stratified | 1024 | 9.7219277e-05 |
| adb-base | Both exhausted | Tuned importance sampling | 1024 | 1.2400041e-05 |
| adb-base | Both exhausted | Scrambled Sobol | 1024 | 0.00023820965 |
| adb-base | Expected loss | Monte Carlo | 16384 | 168631.18 |
| adb-base | Expected loss | Stratified | 16384 | 61159.777 |
| adb-base | Expected loss | Tuned importance sampling | 16384 | 75057.98 |
| adb-base | Expected loss | Scrambled Sobol | 16384 | 10011.324 |
| adb-base | Joint attachment | Monte Carlo | 16384 | 0.0016046964 |
| adb-base | Joint attachment | Stratified | 16384 | 0.00081237385 |
| adb-base | Joint attachment | Tuned importance sampling | 16384 | 0.0012019735 |
| adb-base | Joint attachment | Scrambled Sobol | 16384 | 0.00041453345 |
| adb-base | Loss > $80m | Monte Carlo | 16384 | 0.00085230033 |
| adb-base | Loss > $80m | Stratified | 16384 | 0.0004558638 |
| adb-base | Loss > $80m | Tuned importance sampling | 16384 | 0.00023887504 |
| adb-base | Loss > $80m | Scrambled Sobol | 16384 | 0.00020212718 |
| adb-base | Stop loss > $80m | Monte Carlo | 16384 | 26390.845 |
| adb-base | Stop loss > $80m | Stratified | 16384 | 14247.205 |
| adb-base | Stop loss > $80m | Tuned importance sampling | 16384 | 3817.5087 |
| adb-base | Stop loss > $80m | Scrambled Sobol | 16384 | 6795.1177 |
| adb-base | Both exhausted | Monte Carlo | 16384 | 4.3939354e-05 |
| adb-base | Both exhausted | Stratified | 16384 | 2.4317861e-05 |
| adb-base | Both exhausted | Tuned importance sampling | 16384 | 3.1000103e-06 |
| adb-base | Both exhausted | Scrambled Sobol | 16384 | 3.7392889e-05 |
| adb-base | Expected loss | Monte Carlo | 139264 | 57840.018 |
| adb-base | Expected loss | Stratified | 139264 | 20977.836 |
| adb-base | Expected loss | Tuned importance sampling | 139264 | 25744.675 |
| adb-base | Expected loss | Scrambled Sobol | 139264 | 1769.9174 |
| adb-base | Joint attachment | Monte Carlo | 139264 | 0.00055040631 |
| adb-base | Joint attachment | Stratified | 139264 | 0.0002786457 |
| adb-base | Joint attachment | Tuned importance sampling | 139264 | 0.0004122735 |
| adb-base | Joint attachment | Scrambled Sobol | 139264 | 7.4393226e-05 |
| adb-base | Loss > $80m | Monte Carlo | 139264 | 0.0002923366 |
| adb-base | Loss > $80m | Stratified | 139264 | 0.00015636277 |
| adb-base | Loss > $80m | Tuned importance sampling | 139264 | 8.1933461e-05 |
| adb-base | Loss > $80m | Scrambled Sobol | 139264 | 5.4032257e-05 |
| adb-base | Stop loss > $80m | Monte Carlo | 139264 | 9051.985 |
| adb-base | Stop loss > $80m | Stratified | 139264 | 4886.8445 |
| adb-base | Stop loss > $80m | Tuned importance sampling | 139264 | 1309.3947 |
| adb-base | Stop loss > $80m | Scrambled Sobol | 139264 | 1582.6881 |
| adb-base | Both exhausted | Monte Carlo | 139264 | 1.5071074e-05 |
| adb-base | Both exhausted | Stratified | 139264 | 8.3412212e-06 |
| adb-base | Both exhausted | Tuned importance sampling | 139264 | 1.0632947e-06 |
| adb-base | Both exhausted | Scrambled Sobol | 139264 | 1.0848714e-05 |
| adb-independent | Expected loss | Monte Carlo | 1024 | 655457.77 |
| adb-independent | Expected loss | Stratified | 1024 | 248380.68 |
| adb-independent | Expected loss | Tuned importance sampling | 1024 | 285271.36 |
| adb-independent | Expected loss | Scrambled Sobol | 1024 | 93981.355 |
| adb-independent | Joint attachment | Monte Carlo | 1024 | 0.0050793416 |
| adb-independent | Joint attachment | Stratified | 1024 | 0.0027397817 |
| adb-independent | Joint attachment | Tuned importance sampling | 1024 | 0.0034617973 |
| adb-independent | Joint attachment | Scrambled Sobol | 1024 | 0.0028948976 |
| adb-independent | Loss > $80m | Monte Carlo | 1024 | 0.002639524 |
| adb-independent | Loss > $80m | Stratified | 1024 | 0.0014767223 |
| adb-independent | Loss > $80m | Tuned importance sampling | 1024 | 0.00067694584 |
| adb-independent | Loss > $80m | Scrambled Sobol | 1024 | 0.0014482293 |
| adb-independent | Stop loss > $80m | Monte Carlo | 1024 | 82601.579 |
| adb-independent | Stop loss > $80m | Stratified | 1024 | 46497.382 |
| adb-independent | Stop loss > $80m | Tuned importance sampling | 1024 | 10510.68 |
| adb-independent | Stop loss > $80m | Scrambled Sobol | 1024 | 51263.959 |
| adb-independent | Both exhausted | Monte Carlo | 1024 | 6.1902634e-05 |
| adb-independent | Both exhausted | Stratified | 1024 | 3.5654098e-05 |
| adb-independent | Both exhausted | Tuned importance sampling | 1024 | 3.3367623e-06 |
| adb-independent | Both exhausted | Scrambled Sobol | 1024 | 3.9239179e-06 |
| adb-independent | Expected loss | Monte Carlo | 16384 | 163864.44 |
| adb-independent | Expected loss | Stratified | 16384 | 62106.231 |
| adb-independent | Expected loss | Tuned importance sampling | 16384 | 71317.841 |
| adb-independent | Expected loss | Scrambled Sobol | 16384 | 9112.3296 |
| adb-independent | Joint attachment | Monte Carlo | 16384 | 0.0012698354 |
| adb-independent | Joint attachment | Stratified | 16384 | 0.00068519542 |
| adb-independent | Joint attachment | Tuned importance sampling | 16384 | 0.00086544933 |
| adb-independent | Joint attachment | Scrambled Sobol | 16384 | 0.00030606644 |
| adb-independent | Loss > $80m | Monte Carlo | 16384 | 0.00065988101 |
| adb-independent | Loss > $80m | Stratified | 16384 | 0.0003693315 |
| adb-independent | Loss > $80m | Tuned importance sampling | 16384 | 0.00016923646 |
| adb-independent | Loss > $80m | Scrambled Sobol | 16384 | 0.00021991875 |
| adb-independent | Stop loss > $80m | Monte Carlo | 16384 | 20650.395 |
| adb-independent | Stop loss > $80m | Stratified | 16384 | 11629.327 |
| adb-independent | Stop loss > $80m | Tuned importance sampling | 16384 | 2627.6701 |
| adb-independent | Stop loss > $80m | Scrambled Sobol | 16384 | 5736.2698 |
| adb-independent | Both exhausted | Monte Carlo | 16384 | 1.5475658e-05 |
| adb-independent | Both exhausted | Stratified | 16384 | 8.9197272e-06 |
| adb-independent | Both exhausted | Tuned importance sampling | 16384 | 8.3419056e-07 |
| adb-independent | Both exhausted | Scrambled Sobol | 16384 | 1.4774663e-05 |
| adb-independent | Expected loss | Monte Carlo | 139264 | 56205.041 |
| adb-independent | Expected loss | Stratified | 139264 | 21302.486 |
| adb-independent | Expected loss | Tuned importance sampling | 139264 | 24461.817 |
| adb-independent | Expected loss | Scrambled Sobol | 139264 | 1745.3146 |
| adb-independent | Joint attachment | Monte Carlo | 139264 | 0.00043554995 |
| adb-independent | Joint attachment | Stratified | 139264 | 0.00023502515 |
| adb-independent | Joint attachment | Tuned importance sampling | 139264 | 0.00029684667 |
| adb-independent | Joint attachment | Scrambled Sobol | 139264 | 7.6148256e-05 |
| adb-independent | Loss > $80m | Monte Carlo | 139264 | 0.00022633732 |
| adb-independent | Loss > $80m | Stratified | 139264 | 0.00012668272 |
| adb-independent | Loss > $80m | Tuned importance sampling | 139264 | 5.8047627e-05 |
| adb-independent | Loss > $80m | Scrambled Sobol | 139264 | 6.0121172e-05 |
| adb-independent | Stop loss > $80m | Monte Carlo | 139264 | 7083.0269 |
| adb-independent | Stop loss > $80m | Stratified | 139264 | 3988.927 |
| adb-independent | Stop loss > $80m | Tuned importance sampling | 139264 | 901.2834 |
| adb-independent | Stop loss > $80m | Scrambled Sobol | 139264 | 1023.7873 |
| adb-independent | Both exhausted | Monte Carlo | 139264 | 5.3081071e-06 |
| adb-independent | Both exhausted | Stratified | 139264 | 3.0595666e-06 |
| adb-independent | Both exhausted | Tuned importance sampling | 139264 | 2.86125e-07 |
| adb-independent | Both exhausted | Scrambled Sobol | 139264 | 3.6878809e-06 |
| adb-common-shock | Expected loss | Monte Carlo | 1024 | 691188.53 |
| adb-common-shock | Expected loss | Stratified | 1024 | 250263.51 |
| adb-common-shock | Expected loss | Tuned importance sampling | 1024 | 308681.69 |
| adb-common-shock | Expected loss | Scrambled Sobol | 1024 | 85784.239 |
| adb-common-shock | Joint attachment | Monte Carlo | 1024 | 0.0068445938 |
| adb-common-shock | Joint attachment | Stratified | 1024 | 0.0033780574 |
| adb-common-shock | Joint attachment | Tuned importance sampling | 1024 | 0.0049963214 |
| adb-common-shock | Joint attachment | Scrambled Sobol | 1024 | 0.0040765399 |
| adb-common-shock | Loss > $80m | Monte Carlo | 1024 | 0.0039290933 |
| adb-common-shock | Loss > $80m | Stratified | 1024 | 0.0020569418 |
| adb-common-shock | Loss > $80m | Tuned importance sampling | 1024 | 0.0011584306 |
| adb-common-shock | Loss > $80m | Scrambled Sobol | 1024 | 0.0019980929 |
| adb-common-shock | Stop loss > $80m | Monte Carlo | 1024 | 123879.3 |
| adb-common-shock | Stop loss > $80m | Stratified | 1024 | 65627.39 |
| adb-common-shock | Stop loss > $80m | Tuned importance sampling | 1024 | 19298.448 |
| adb-common-shock | Stop loss > $80m | Scrambled Sobol | 1024 | 90476.344 |
| adb-common-shock | Both exhausted | Monte Carlo | 1024 | 0.00020728812 |
| adb-common-shock | Both exhausted | Stratified | 1024 | 0.00011308281 |
| adb-common-shock | Both exhausted | Tuned importance sampling | 1024 | 1.7257805e-05 |
| adb-common-shock | Both exhausted | Scrambled Sobol | 1024 | 4.4001542e-05 |
| adb-common-shock | Expected loss | Monte Carlo | 16384 | 172797.13 |
| adb-common-shock | Expected loss | Stratified | 16384 | 62575.811 |
| adb-common-shock | Expected loss | Tuned importance sampling | 16384 | 77170.422 |
| adb-common-shock | Expected loss | Scrambled Sobol | 16384 | 10448.788 |
| adb-common-shock | Joint attachment | Monte Carlo | 16384 | 0.0017111484 |
| adb-common-shock | Joint attachment | Stratified | 16384 | 0.00084468326 |
| adb-common-shock | Joint attachment | Tuned importance sampling | 16384 | 0.0012490804 |
| adb-common-shock | Joint attachment | Scrambled Sobol | 16384 | 0.00055323789 |
| adb-common-shock | Loss > $80m | Monte Carlo | 16384 | 0.00098227332 |
| adb-common-shock | Loss > $80m | Stratified | 16384 | 0.00051436287 |
| adb-common-shock | Loss > $80m | Tuned importance sampling | 16384 | 0.00028960765 |
| adb-common-shock | Loss > $80m | Scrambled Sobol | 16384 | 0.00023302316 |
| adb-common-shock | Stop loss > $80m | Monte Carlo | 16384 | 30969.824 |
| adb-common-shock | Stop loss > $80m | Stratified | 16384 | 16411.388 |
| adb-common-shock | Stop loss > $80m | Tuned importance sampling | 16384 | 4824.6119 |
| adb-common-shock | Stop loss > $80m | Scrambled Sobol | 16384 | 5797.8002 |
| adb-common-shock | Both exhausted | Monte Carlo | 16384 | 5.182203e-05 |
| adb-common-shock | Both exhausted | Stratified | 16384 | 2.8285044e-05 |
| adb-common-shock | Both exhausted | Tuned importance sampling | 16384 | 4.3144512e-06 |
| adb-common-shock | Both exhausted | Scrambled Sobol | 16384 | 5.1117494e-05 |
| adb-common-shock | Expected loss | Monte Carlo | 139264 | 59268.928 |
| adb-common-shock | Expected loss | Stratified | 139264 | 21463.528 |
| adb-common-shock | Expected loss | Tuned importance sampling | 139264 | 26469.236 |
| adb-common-shock | Expected loss | Scrambled Sobol | 139264 | 2523.3291 |
| adb-common-shock | Joint attachment | Monte Carlo | 139264 | 0.00058691907 |
| adb-common-shock | Joint attachment | Stratified | 139264 | 0.00028972739 |
| adb-common-shock | Joint attachment | Tuned importance sampling | 139264 | 0.00042843103 |
| adb-common-shock | Joint attachment | Scrambled Sobol | 139264 | 9.1107511e-05 |
| adb-common-shock | Loss > $80m | Monte Carlo | 139264 | 0.00033691697 |
| adb-common-shock | Loss > $80m | Stratified | 139264 | 0.00017642759 |
| adb-common-shock | Loss > $80m | Tuned importance sampling | 139264 | 9.9334603e-05 |
| adb-common-shock | Loss > $80m | Scrambled Sobol | 139264 | 7.1749103e-05 |
| adb-common-shock | Stop loss > $80m | Monte Carlo | 139264 | 10622.562 |
| adb-common-shock | Stop loss > $80m | Stratified | 139264 | 5629.1515 |
| adb-common-shock | Stop loss > $80m | Tuned importance sampling | 139264 | 1654.8282 |
| adb-common-shock | Stop loss > $80m | Scrambled Sobol | 139264 | 1984.5434 |
| adb-common-shock | Both exhausted | Monte Carlo | 139264 | 1.777481e-05 |
| adb-common-shock | Both exhausted | Stratified | 139264 | 9.7019802e-06 |
| adb-common-shock | Both exhausted | Tuned importance sampling | 139264 | 1.4798445e-06 |
| adb-common-shock | Both exhausted | Scrambled Sobol | 139264 | 1.5244952e-05 |
| adb-rain-stress | Expected loss | Monte Carlo | 1024 | 682640.73 |
| adb-rain-stress | Expected loss | Stratified | 1024 | 299972.67 |
| adb-rain-stress | Expected loss | Tuned importance sampling | 1024 | 305754.2 |
| adb-rain-stress | Expected loss | Scrambled Sobol | 1024 | 68728.03 |
| adb-rain-stress | Joint attachment | Monte Carlo | 1024 | 0.0079977253 |
| adb-rain-stress | Joint attachment | Stratified | 1024 | 0.004488626 |
| adb-rain-stress | Joint attachment | Tuned importance sampling | 1024 | 0.0064503782 |
| adb-rain-stress | Joint attachment | Scrambled Sobol | 1024 | 0.0036379714 |
| adb-rain-stress | Loss > $80m | Monte Carlo | 1024 | 0.0035685806 |
| adb-rain-stress | Loss > $80m | Stratified | 1024 | 0.0021613947 |
| adb-rain-stress | Loss > $80m | Tuned importance sampling | 1024 | 0.001025151 |
| adb-rain-stress | Loss > $80m | Scrambled Sobol | 1024 | 0.0022222669 |
| adb-rain-stress | Stop loss > $80m | Monte Carlo | 1024 | 109399.76 |
| adb-rain-stress | Stop loss > $80m | Stratified | 1024 | 66804.909 |
| adb-rain-stress | Stop loss > $80m | Tuned importance sampling | 1024 | 16390.377 |
| adb-rain-stress | Stop loss > $80m | Scrambled Sobol | 1024 | 67370.859 |
| adb-rain-stress | Both exhausted | Monte Carlo | 1024 | 0.00026003467 |
| adb-rain-stress | Both exhausted | Stratified | 1024 | 0.00016290778 |
| adb-rain-stress | Both exhausted | Tuned importance sampling | 1024 | 1.8787614e-05 |
| adb-rain-stress | Both exhausted | Scrambled Sobol | 1024 | 0.00023653069 |
| adb-rain-stress | Expected loss | Monte Carlo | 16384 | 170660.18 |
| adb-rain-stress | Expected loss | Stratified | 16384 | 75009.195 |
| adb-rain-stress | Expected loss | Tuned importance sampling | 16384 | 76438.55 |
| adb-rain-stress | Expected loss | Scrambled Sobol | 16384 | 7849.8009 |
| adb-rain-stress | Joint attachment | Monte Carlo | 16384 | 0.0019994313 |
| adb-rain-stress | Joint attachment | Stratified | 16384 | 0.0011224402 |
| adb-rain-stress | Joint attachment | Tuned importance sampling | 16384 | 0.0016125946 |
| adb-rain-stress | Joint attachment | Scrambled Sobol | 16384 | 0.00043918694 |
| adb-rain-stress | Loss > $80m | Monte Carlo | 16384 | 0.00089214514 |
| adb-rain-stress | Loss > $80m | Stratified | 16384 | 0.00054053767 |
| adb-rain-stress | Loss > $80m | Tuned importance sampling | 16384 | 0.00025628776 |
| adb-rain-stress | Loss > $80m | Scrambled Sobol | 16384 | 0.00038795429 |
| adb-rain-stress | Stop loss > $80m | Monte Carlo | 16384 | 27349.939 |
| adb-rain-stress | Stop loss > $80m | Stratified | 16384 | 16707.445 |
| adb-rain-stress | Stop loss > $80m | Tuned importance sampling | 16384 | 4097.5943 |
| adb-rain-stress | Stop loss > $80m | Scrambled Sobol | 16384 | 6341.2892 |
| adb-rain-stress | Both exhausted | Monte Carlo | 16384 | 6.5008667e-05 |
| adb-rain-stress | Both exhausted | Stratified | 16384 | 4.0750114e-05 |
| adb-rain-stress | Both exhausted | Tuned importance sampling | 16384 | 4.6969034e-06 |
| adb-rain-stress | Both exhausted | Scrambled Sobol | 16384 | 5.6979525e-05 |
| adb-rain-stress | Expected loss | Monte Carlo | 139264 | 58535.96 |
| adb-rain-stress | Expected loss | Stratified | 139264 | 25728.266 |
| adb-rain-stress | Expected loss | Tuned importance sampling | 139264 | 26218.206 |
| adb-rain-stress | Expected loss | Scrambled Sobol | 139264 | 1871.0884 |
| adb-rain-stress | Joint attachment | Monte Carlo | 139264 | 0.00068579928 |
| adb-rain-stress | Joint attachment | Stratified | 139264 | 0.00038499958 |
| adb-rain-stress | Joint attachment | Tuned importance sampling | 139264 | 0.00055311537 |
| adb-rain-stress | Joint attachment | Scrambled Sobol | 139264 | 0.0001031572 |
| adb-rain-stress | Loss > $80m | Monte Carlo | 139264 | 0.00030600326 |
| adb-rain-stress | Loss > $80m | Stratified | 139264 | 0.00018540672 |
| adb-rain-stress | Loss > $80m | Tuned importance sampling | 139264 | 8.7905976e-05 |
| adb-rain-stress | Loss > $80m | Scrambled Sobol | 139264 | 5.8184574e-05 |
| adb-rain-stress | Stop loss > $80m | Monte Carlo | 139264 | 9380.9516 |
| adb-rain-stress | Stop loss > $80m | Stratified | 139264 | 5730.7324 |
| adb-rain-stress | Stop loss > $80m | Tuned importance sampling | 139264 | 1405.4633 |
| adb-rain-stress | Stop loss > $80m | Scrambled Sobol | 139264 | 1598.737 |
| adb-rain-stress | Both exhausted | Monte Carlo | 139264 | 2.2297789e-05 |
| adb-rain-stress | Both exhausted | Stratified | 139264 | 1.3977642e-05 |
| adb-rain-stress | Both exhausted | Tuned importance sampling | 139264 | 1.6110246e-06 |
| adb-rain-stress | Both exhausted | Scrambled Sobol | 139264 | 1.94788e-05 |
| adb-rain-cover | Expected loss | Monte Carlo | 1024 | 614978.45 |
| adb-rain-cover | Expected loss | Stratified | 1024 | 197474.87 |
| adb-rain-cover | Expected loss | Tuned importance sampling | 1024 | 289524.95 |
| adb-rain-cover | Expected loss | Scrambled Sobol | 1024 | 125984.47 |
| adb-rain-cover | Joint attachment | Monte Carlo | 1024 | 0.0064187855 |
| adb-rain-cover | Joint attachment | Stratified | 1024 | 0.0032487509 |
| adb-rain-cover | Joint attachment | Tuned importance sampling | 1024 | 0.0039441161 |
| adb-rain-cover | Joint attachment | Scrambled Sobol | 1024 | 0.0043421491 |
| adb-rain-cover | Loss > $80m | Monte Carlo | 1024 | 0.0026048576 |
| adb-rain-cover | Loss > $80m | Stratified | 1024 | 0.0014071363 |
| adb-rain-cover | Loss > $80m | Tuned importance sampling | 1024 | 0.00052137949 |
| adb-rain-cover | Loss > $80m | Scrambled Sobol | 1024 | 0.0021057914 |
| adb-rain-cover | Stop loss > $80m | Monte Carlo | 1024 | 73414.732 |
| adb-rain-cover | Stop loss > $80m | Stratified | 1024 | 39808.557 |
| adb-rain-cover | Stop loss > $80m | Tuned importance sampling | 1024 | 9734.0064 |
| adb-rain-cover | Stop loss > $80m | Scrambled Sobol | 1024 | 63373.778 |
| adb-rain-cover | Both exhausted | Monte Carlo | 1024 | 0.00017575742 |
| adb-rain-cover | Both exhausted | Stratified | 1024 | 9.7219277e-05 |
| adb-rain-cover | Both exhausted | Tuned importance sampling | 1024 | 7.0615623e-06 |
| adb-rain-cover | Both exhausted | Scrambled Sobol | 1024 | 3.1633046e-05 |
| adb-rain-cover | Expected loss | Monte Carlo | 16384 | 153744.61 |
| adb-rain-cover | Expected loss | Stratified | 16384 | 49378.003 |
| adb-rain-cover | Expected loss | Tuned importance sampling | 16384 | 72381.237 |
| adb-rain-cover | Expected loss | Scrambled Sobol | 16384 | 14635.002 |
| adb-rain-cover | Joint attachment | Monte Carlo | 16384 | 0.0016046964 |
| adb-rain-cover | Joint attachment | Stratified | 16384 | 0.00081237385 |
| adb-rain-cover | Joint attachment | Tuned importance sampling | 16384 | 0.00098602903 |
| adb-rain-cover | Joint attachment | Scrambled Sobol | 16384 | 0.00050211402 |
| adb-rain-cover | Loss > $80m | Monte Carlo | 16384 | 0.00065121441 |
| adb-rain-cover | Loss > $80m | Stratified | 16384 | 0.000351905 |
| adb-rain-cover | Loss > $80m | Tuned importance sampling | 16384 | 0.00013034487 |
| adb-rain-cover | Loss > $80m | Scrambled Sobol | 16384 | 0.00039260908 |
| adb-rain-cover | Stop loss > $80m | Monte Carlo | 16384 | 18353.683 |
| adb-rain-cover | Stop loss > $80m | Stratified | 16384 | 9955.7333 |
| adb-rain-cover | Stop loss > $80m | Tuned importance sampling | 16384 | 2433.5016 |
| adb-rain-cover | Stop loss > $80m | Scrambled Sobol | 16384 | 9876.9766 |
| adb-rain-cover | Both exhausted | Monte Carlo | 16384 | 4.3939354e-05 |
| adb-rain-cover | Both exhausted | Stratified | 16384 | 2.4317861e-05 |
| adb-rain-cover | Both exhausted | Tuned importance sampling | 16384 | 1.7653906e-06 |
| adb-rain-cover | Both exhausted | Scrambled Sobol | 16384 | 3.7278919e-05 |
| adb-rain-cover | Expected loss | Monte Carlo | 139264 | 52733.967 |
| adb-rain-cover | Expected loss | Stratified | 139264 | 16936.704 |
| adb-rain-cover | Expected loss | Tuned importance sampling | 139264 | 24826.559 |
| adb-rain-cover | Expected loss | Scrambled Sobol | 139264 | 2618.971 |
| adb-rain-cover | Joint attachment | Monte Carlo | 139264 | 0.00055040631 |
| adb-rain-cover | Joint attachment | Stratified | 139264 | 0.0002786457 |
| adb-rain-cover | Joint attachment | Tuned importance sampling | 139264 | 0.00033820517 |
| adb-rain-cover | Joint attachment | Scrambled Sobol | 139264 | 8.5743112e-05 |
| adb-rain-cover | Loss > $80m | Monte Carlo | 139264 | 0.0002233647 |
| adb-rain-cover | Loss > $80m | Stratified | 139264 | 0.00012070487 |
| adb-rain-cover | Loss > $80m | Tuned importance sampling | 139264 | 4.4707923e-05 |
| adb-rain-cover | Loss > $80m | Scrambled Sobol | 139264 | 0.00010779327 |
| adb-rain-cover | Stop loss > $80m | Monte Carlo | 139264 | 6295.2613 |
| adb-rain-cover | Stop loss > $80m | Stratified | 139264 | 3414.8611 |
| adb-rain-cover | Stop loss > $80m | Tuned importance sampling | 139264 | 834.68417 |
| adb-rain-cover | Stop loss > $80m | Scrambled Sobol | 139264 | 2085.6167 |
| adb-rain-cover | Both exhausted | Monte Carlo | 139264 | 1.5071074e-05 |
| adb-rain-cover | Both exhausted | Stratified | 139264 | 8.3412212e-06 |
| adb-rain-cover | Both exhausted | Tuned importance sampling | 139264 | 6.0552398e-07 |
| adb-rain-cover | Both exhausted | Scrambled Sobol | 139264 | 1.3314107e-05 |
