* =============================================================================
* DAS604 Suy diễn nhân quả (ThS BECONAN), mã minh họa chương 1-3: mô phỏng thiên lệch lựa chọn, RCT.
* Dữ liệu sinh ngẫu nhiên; bộ sinh số của Stata Web khác Stata nên số lệch nhẹ, kết luận không đổi.
* =============================================================================

clear all
set more off

di "===== CH1: thien lech lua chon (n=5000, seed 123) ====="
set seed 123
set obs 5000
gen gocgan  = rnormal()
gen join    = rbinomial(1, invlogit(1.2*gocgan))
gen chitieu = 0.5*join + 1.0*gocgan + rnormal()
quietly reg chitieu join
di "NAIVE (so sanh tho) = " %6.4f _b[join]
quietly reg chitieu join gocgan
di "ADJUSTED (giu goc gan) = " %6.4f _b[join]

di "===== CH3: ITT / LATE (n=5000, seed 7) ====="
clear
set seed 7
set obs 5000
gen z      = rbinomial(1, 0.5)
gen comply = rbinomial(1, 0.6)
gen d      = z*comply
gen y      = 0.5*d + rnormal()
quietly reg y z
local itt = _b[z]
quietly reg d z
local pcomp = _b[z]
di "ITT   = " %6.4f `itt'
di "PCOMP = " %6.4f `pcomp'
di "LATE Wald = " %6.4f `itt'/`pcomp'
quietly ivregress 2sls y (d = z)
di "LATE 2SLS = " %6.4f _b[d]
