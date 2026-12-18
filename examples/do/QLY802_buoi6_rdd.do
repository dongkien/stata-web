* =============================================================================
* BẢN DÙNG TRÊN STATA WEB (27/11/2026), học phần QLY802
* Sửa so với bản gốc: coefplot dùng label() cho từng mô hình thay cho rename(),
* vì rename() trong coefplot đổi tên hệ số chứ không đổi tên mô hình.
* =============================================================================

*===============================================================================
* HỌC PHẦN: ĐÁNH GIÁ TÁC ĐỘNG CHÍNH SÁCH - TS QLKT 1B - FTU
* BUỔI 6: Regression Discontinuity Design
*
* Tác giả: TS. Đỗ Ngọc Kiên   ·   Ngày: 18/05/2026
*
* Mục tiêu do-file:
*   1. rdplot trực quan jump tại cutoff
*   2. Sharp RDD với rdrobust (CCT 2014)
*   3. McCrary manipulation test với rddensity
*   4. Balance test trên covariates
*   5. Placebo cutoffs
*   6. Bandwidth sensitivity
*   7. Fuzzy RDD (D_fuzzy)
*   8. Donut RDD
*   9. ĐỒ THỊ: rdplot, density, balance, coefplot
*   10. Xuất bảng kết quả
*
* Yêu cầu Stata 15+ với packages: rdrobust, rddensity, lpdensity, coefplot, estout
*===============================================================================

version 15
clear all
set more off

* (Chạy 1 lần) Cài packages
* ssc install rdrobust,    replace
* net install rddensity, from(https://raw.githubusercontent.com/rdpackages/rddensity/master/stata) replace
* net install lpdensity, from(https://raw.githubusercontent.com/nppackages/lpdensity/main/stata) replace
* ssc install coefplot,    replace
* ssc install estout,      replace

use "rdd_scholarship.dta", clear
summarize Y score D D_fuzzy family_inc, sep(0)

*===============================================================================
* 1. ĐỒ THỊ 1 — rdplot trực quan
*===============================================================================
rdplot Y score, c(60) p(1) nbins(20) ///
    graph_options(title("Đồ thị 1: RDD — Y theo running variable") ///
        subtitle("Đường thẳng đỏ: cutoff = 60", size(small)) ///
        xtitle("Điểm thi") ytitle("Log thu nhập") ///
        xline(60, lcolor(red) lpattern(dash)))
graph export plot1_rdplot.png, replace width(1600)

*===============================================================================
* 2. SHARP RDD chính thức — rdrobust với MSE-optimal bandwidth
*===============================================================================
rdrobust Y score, c(60) p(1) kernel(triangular) bwselect(mserd) ///
    vce(hc1) all
estimates store M1_opt
* Báo cáo 3 hệ số: Conventional, Bias-corrected, Robust

*===============================================================================
* 3. ROBUSTNESS — bandwidth khác nhau
*===============================================================================
rdrobust Y score, c(60) p(1) h(5)
estimates store M2_h5
rdrobust Y score, c(60) p(1) h(20)
estimates store M3_h20

* Local quadratic
rdrobust Y score, c(60) p(2) kernel(triangular) bwselect(mserd)
estimates store M4_p2

*===============================================================================
* 4. McCRARY MANIPULATION TEST — rddensity
*===============================================================================
display _newline "*** McCrary manipulation test ***"
rddensity score, c(60) all
* Output: p-value cho jump in density tại c=60
* Kỳ vọng p > 0.1 → không bằng chứng manipulation

* ĐỒ THỊ 2 — Density plot
rddensity score, c(60) plot ///
    graph_opt(title("Đồ thị 2: McCrary density test") ///
        subtitle("Kiểm tra manipulation tại cutoff", size(small)) ///
        xtitle("Điểm thi") xline(60, lcolor(red) lpattern(dash)))
graph export plot2_mccrary_density.png, replace width(1600)

*===============================================================================
* 5. BALANCE TEST trên covariates
*===============================================================================
display _newline "*** Balance test: family_inc ***"
rdrobust family_inc score, c(60) p(1)
display _newline "*** Balance test: gender ***"
rdrobust gender score, c(60) p(1)

* ĐỒ THỊ 3 — Balance plot
rdplot family_inc score, c(60) p(1) nbins(20) ///
    graph_options(title("Đồ thị 3: Balance — family_inc theo score") ///
        subtitle("Không nên có jump tại cutoff", size(small)) ///
        xtitle("Điểm") ytitle("Thu nhập GĐ (chuẩn hoá)") ///
        xline(60, lcolor(red) lpattern(dash)))
graph export plot3_balance_familyinc.png, replace width(1600)

*===============================================================================
* 6. PLACEBO CUTOFFS — kỳ vọng KHÔNG có jump
*===============================================================================
foreach cc of numlist 55 58 62 65 {
    display _newline "*** Placebo cutoff = `cc' ***"
    rdrobust Y score if score >= `cc'-5 & score <= `cc'+5, c(`cc') p(1)
}

*===============================================================================
* 7. FUZZY RDD với D_fuzzy
*===============================================================================
rdrobust Y score, c(60) fuzzy(D_fuzzy) p(1) kernel(triangular) bwselect(mserd)
estimates store M5_fuzzy
* Output: τ_FRD và first-stage F

*===============================================================================
* 8. DONUT RDD (robustness vs manipulation)
*===============================================================================
rdrobust Y score if abs(score-60) > 1, c(60) p(1)
estimates store M6_donut

*===============================================================================
* 9. ĐỒ THỊ 4 — Coefplot so sánh các specifications
*===============================================================================
coefplot (M1_opt, label("Optimal h")) (M2_h5, label("h = 5")) (M3_h20, label("h = 20")) ///
    (M4_p2, label("Quadratic")) (M5_fuzzy, label("Fuzzy")) (M6_donut, label("Donut")), ///
    keep(*Conventional*) ///
    vertical yline(0.20, lpattern(dash) lcolor(green)) ///
    title("Đồ thị 4: So sánh các specifications RDD") ///
    subtitle("Đường xanh: β thật = 0.20 trong DGP", size(small)) ///
    ytitle("Hệ số ước lượng (95% CI)") ciopts(recast(rcap))
graph export plot4_compare_specs.png, replace width(1600)

*===============================================================================
* 10. XUẤT BẢNG kết quả ra Word
*===============================================================================
esttab M1_opt M2_h5 M3_h20 M4_p2 M5_fuzzy M6_donut using table_buoi6.rtf, ///
    replace b(%9.3f) se(%9.3f) ///
    mtitles("Optimal h" "h=5" "h=20" "Quadratic" "Fuzzy" "Donut") ///
    title("Bảng RDD - Buoi 6") ///
    addnotes("True ATT at cutoff = 0.20. Bandwidth selected by MSE-optimal (CCT 2014).")

*===============================================================================
* 11. BÀI TẬP MỞ RỘNG
*===============================================================================
* (a) Geographic RDD: chia mẫu theo region, chạy RDD trong từng region
* (b) Covariate-adjusted RDD: rdrobust Y score, c(60) covs(family_inc gender)
* (c) Non-parametric kiểm tra polynomial bậc: thử p(2), p(3) và so sánh
* (d) Replication: thử seed khác trong DGP và xem β̂ có ổn không

*===============================================================================
* GHI CHÚ CHO NCS:
*   1. Báo cáo BA bộ kết quả: Conventional, Bias-corrected, Robust CI (CCT 2014).
*   2. McCrary p < 0.05 → suy nghĩ nghiêm túc về manipulation → Donut RDD.
*   3. Diễn giải LATE TẠI CUTOFF — không phải ATE toàn dân số.
*   4. Tài liệu: Cattaneo, Idrobo, Titiunik (2020) "A Practical Introduction to RDD".
*===============================================================================
* End of do-file
