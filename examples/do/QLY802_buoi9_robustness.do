* =============================================================================
* BẢN DÙNG TRÊN STATA WEB (27/11/2026), học phần QLY802
* Sửa so với bản gốc: psacalc rmax() chỉ nhận một con số nên tính trước vào local.
* Lưu ý Stata Web: ddml chia fold ngẫu nhiên khác Stata nên hệ số lệch nhẹ (0,265 so với 0,266).
* =============================================================================

*===============================================================================
* HỌC PHẦN: ĐÁNH GIÁ TÁC ĐỘNG CHÍNH SÁCH - TS QLKT 1B - FTU
* BUỔI 9: Heterogeneity + Robustness + Replication & Transparency
*
* Tác giả: TS. Đỗ Ngọc Kiên   ·   Ngày: 25/05/2026
*
* Mục tiêu do-file:
*   PHẦN A — HETEROGENEITY (HTE)
*     1. Subgroup analysis
*     2. Interaction terms + margins
*     3. Double/Debiased ML (ddml package)
*     4. Tham khảo: causal forest qua grf package trong R
*   PHẦN B — ROBUSTNESS
*     5. Multiple specifications matrix (≥5 specs)
*     6. Oster (2019) δ-ratio (psacalc)
*     7. Sensitivity to subsample, bandwidth, controls
*     8. Coefplot — coefficient stability
*   PHẦN C — REPLICATION
*     9. Master script structure template
*     10. Pre-registration analysis plan template
*===============================================================================

version 15
clear all
set more off

* (Chạy 1 lần)
* ssc install psacalc,    replace
* ssc install ddml,       replace
* ssc install rforest,    replace
* ssc install coefplot,   replace
* ssc install estout,     replace

use "sample_buoi9.dta", clear
summarize Y D X1 X2 X3 X4 X5, sep(0)

*===============================================================================
* PHẦN A — HETEROGENEITY (HTE)
*===============================================================================

*--- Bước 1: Subgroup analysis theo group (4 nhóm) ---*
forvalues k = 1/4 {
    display _newline "*** Subgroup `k' ***"
    regress Y D X1 X2 X3 if group == `k', vce(robust)
    estimates store sub_`k'
}
coefplot sub_1 sub_2 sub_3 sub_4, keep(D) vertical ///
    yline(0, lcolor(gray)) ///
    title("Subgroup ATEs — 4 nhóm") ///
    ytitle("β̂_D với 95% CI") ///
    ciopts(recast(rcap))
graph export plot1_subgroup.png, replace width(1600)

*--- Bước 2: Interaction terms — CATE linear in X1 ---*
regress Y c.D##c.X1 X2 X3 X4 X5, vce(robust)
estimates store M_inter

* margins: CATE tại từng giá trị X1
margins, dydx(D) at(X1=(-2(0.5)2))
marginsplot, title("CATE theo X1 — linear projection") ///
    xtitle("X1 (chuẩn hoá)") ytitle("CATE")
graph export plot2_cate_linear.png, replace width(1600)

*--- Bước 3: Double/Debiased ML (Chernozhukov et al. 2018, Ahrens et al. 2024) ---*
* Cần ddml package; mô hình partial linear
ddml init partial, kfolds(5)
ddml E[Y|X]: reg Y X1 X2 X3 X4 X5
ddml E[D|X]: reg D X1 X2 X3 X4 X5
ddml crossfit
ddml estimate, robust
estimates store M_DML

*--- Bước 4: Tham khảo causal forest (R script) ---*
* Stata còn hạn chế cho causal forest; xem causal_forest_b9.R đính kèm
* Chạy: Rscript causal_forest_b9.R sample_buoi9.csv

*===============================================================================
* PHẦN B — ROBUSTNESS
*===============================================================================

*--- Bước 5: Multiple specifications matrix ---*
regress Y D, vce(robust)
estimates store M1_naive
regress Y D X1, vce(robust)
estimates store M2_X1
regress Y D X1 X2 X3, vce(robust)
estimates store M3_X123
regress Y D X1 X2 X3 X4 X5, vce(robust)
estimates store M4_full
regress Y D X1 X2 X3 X4 X5 i.region i.year, vce(cluster id)
estimates store M5_FE

* Coefplot — coefficient stability
coefplot M1_naive M2_X1 M3_X123 M4_full M5_FE, keep(D) vertical ///
    yline(0, lcolor(gray)) ///
    title("Coefficient stability — D across 5 specs") ///
    subtitle("Ổn định = bằng chứng cho identification", size(small)) ///
    ytitle("β̂_D với 95% CI") ciopts(recast(rcap))
graph export plot3_coef_stability.png, replace width(1600)

*--- Bước 6: Oster (2019) δ-ratio ---*
regress Y D X1 X2 X3 X4 X5, vce(robust)
* rmax() chỉ nhận một con số, tính trước vào local
local rmax = min(1, 1.3*e(r2))
psacalc delta D, rmax(`rmax')
* Diễn giải:
*   - delta > 1: cần unobservables QUAN TRỌNG HƠN observables để 'huỷ' β̂_D
*   - delta < 0: dấu của bias có thể trái với observables
*   - delta ≈ 1: phải lo lắng

*--- Bước 7: Sensitivity to subsample ---*
* (a) Loại outliers (trim 1%)
summarize Y, detail
generate trim_low = `r(p1)'
generate trim_high = `r(p99)'
regress Y D X1 X2 X3 X4 X5 if Y >= trim_low & Y <= trim_high, vce(robust)
estimates store M6_trim

* (b) Subsample theo region
forvalues r = 1/6 {
    capture {
        regress Y D X1 X2 X3 X4 X5 if region == `r', vce(robust)
        estimates store M_reg_`r'
    }
}

*--- Bước 8: Sensitivity to controls (Leamer's extreme bounds) ---*
* Chạy tất cả combinations của controls
* (Đơn giản hoá: lấy 5 specs với combinations khác nhau)
foreach combo in "X1 X2" "X1 X3" "X2 X4" "X3 X5" "X1 X2 X3" {
    regress Y D `combo', vce(robust)
    display "Spec: `combo' — β̂_D = " _b[D] " SE = " _se[D]
}

*--- Bước 9: Xuất bảng tổng hợp ---*
esttab M1_naive M2_X1 M3_X123 M4_full M5_FE M_DML using table_buoi9.rtf, ///
    replace b(%9.4f) se(%9.4f) star(* 0.10 ** 0.05 *** 0.01) ///
    keep(D) ///
    mtitles("Naive" "+X1" "+X1-X3" "+X1-X5" "+FE" "DML") ///
    title("Robustness Bảng - Buoi 9") ///
    addnotes("Robust SE. Specs khác nhau cho coefficient stability.")

*===============================================================================
* PHẦN C — REPLICATION SETUP
*===============================================================================
* Master script template — file này SẼ là master nếu áp dụng workflow chuẩn:
*
* === project_root/master.do ===
* clear all
* set more off
* version 15
* cd "C:/path/to/project"
*
* * 1. Cleaning
* do code/01_cleaning.do
*
* * 2. Analysis main
* do code/02_analysis_main.do
*
* * 3. Robustness
* do code/03_robustness.do
*
* * 4. Tables and figures
* do code/04_tables_figures.do
*
* === FOLDER STRUCTURE ===
* project_root/
*   ├── master.do
*   ├── README.md
*   ├── data/raw/, data/intermediate/, data/final/
*   ├── code/01_*.do, 02_*.do, ...
*   ├── output/tables/, output/figures/, output/logs/
*   └── prereg/analysis_plan.pdf

*===============================================================================
* GHI CHÚ:
*   1. Đồ thị bắt buộc: subgroup, CATE linear, coefficient stability.
*   2. Báo cáo psacalc delta cùng β̂_D trong applied paper.
*   3. ddml là 'state of the art' (Ahrens et al. 2024).
*   4. Pre-register confirmatory studies tại OSF.io trước khi nhìn data.
*===============================================================================
* End of do-file
