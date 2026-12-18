* =============================================================================
* BẢN DÙNG TRÊN STATA WEB (27/11/2026), học phần QLY802
* Sửa so với bản gốc để chạy trọn trên Stata thật (Stata 19) và Stata Web:
*  - csdid_plot không nhận title()/scheme(): vẽ sau csdid_estat event.
*  - Lưu ATT của csdid bằng csdid_estat simple, post (hệ số tên ATT, không phải _did_avg).
*  - did_imputation: bỏ wtr(ln_emp), thêm minn(0); bản gốc bị bỏ hết tau0-tau5.
*  - estimates restore M3_ES trước test es_lead_3 es_lead_2.
* Lưu ý Stata Web: csdid chưa dùng biến kiểm soát (pop_density) nên ATT lệch nhẹ
* so với Stata (0,0989 so với 0,1003); các ước lượng khác khớp Stata.
* =============================================================================

*===============================================================================
* HỌC PHẦN: ĐÁNH GIÁ TÁC ĐỘNG CHÍNH SÁCH (Quantitative Policy Impact Evaluation)
* CHƯƠNG TRÌNH TIẾN SĨ QUẢN LÝ KINH TẾ - TS QLKT 1B - FTU
*
* BUỔI 5: Difference-in-Differences và Event Study
*
* Tác giả: TS. Đỗ Ngọc Kiên
* Ngày:    15/05/2026
*
* Mục tiêu do-file:
*   1. DiD 2x2 đơn giản và TWFE
*   2. Kiểm tra parallel trends (đồ thị + pre-trends test)
*   3. Event study design + VẼ event study plot
*   4. Goodman-Bacon decomposition
*   5. CSDID (Callaway-Sant'Anna 2021)
*   6. did_imputation (Borusyak-Jaravel-Spiess)
*   7. So sánh các estimator
*   8. ĐỒ THỊ: parallel trends, event study, coefplot OLS vs IV
*
* Yêu cầu: Stata 15+ với packages: reghdfe, coefplot, csdid, drdid,
*          did_imputation, bacondecomp, eventstudyinteract
*===============================================================================

version 15
clear all
set more off

* (Chạy 1 lần) Cài packages — bỏ comment khi cần
* ssc install require,            replace
* ssc install reghdfe,            replace
* ssc install ftools,              replace
* ssc install coefplot,            replace
* ssc install bacondecomp,         replace
* ssc install csdid,               replace
* ssc install drdid,               replace
* ssc install did_imputation,      replace
* ssc install avar,                replace
* ssc install eventstudyinteract,  replace

* SỬA cd cho phù hợp máy của bạn
* cd "C:/Users/<your_path>/Buoi5_DiD"

*===============================================================================
* 1. MỞ DỮ LIỆU PANEL
*===============================================================================
use "did_minwage.dta", clear
xtset province_id year

describe
summarize ln_emp ln_wage D pop_density, sep(0)
tabulate g_treat
tabulate year D

*===============================================================================
* 2. ĐỒ THỊ 1 — Trends của 2 nhóm theo thời gian (parallel trends visual)
*===============================================================================
preserve
    collapse (mean) ln_emp, by(treated year)
    twoway (line ln_emp year if treated==1, lcolor(red) lwidth(medthick)) ///
           (line ln_emp year if treated==0, lcolor(blue) lwidth(medthick)), ///
           legend(order(1 "Treated provinces" 2 "Never-treated") position(6)) ///
           xline(2016.5, lpattern(dash) lcolor(gray)) ///
           title("Đồ thị 1: Trends của 2 nhóm — kiểm tra parallel trends") ///
           subtitle("Dấu thẳng đứng: thời điểm đa số áp dụng chính sách", size(small)) ///
           xtitle("Năm") ytitle("ln(Employment) - mean") ///
           scheme(s2color)
    graph export plot1_parallel_trends.png, replace width(1600)
restore

*===============================================================================
* 3. DiD 2x2 ĐƠN GIẢN (treat × post)
*===============================================================================
gen did_simple = treated * post
regress ln_emp treated post did_simple pop_density, vce(cluster province_id)
estimates store M1_DiD2x2
display _newline "DiD 2x2 estimate = " _b[did_simple]

*===============================================================================
* 4. TWFE — Two-Way Fixed Effects
*===============================================================================
reghdfe ln_emp D pop_density, absorb(province_id year) vce(cluster province_id)
estimates store M2_TWFE
display _newline "TWFE estimate = " _b[D]

*===============================================================================
* 5. EVENT STUDY DESIGN — với leads & lags
*===============================================================================
* Tạo event_time
gen event_time = year - g_treat if g_treat > 0
* Đặt giá trị neutral cho never-treated (sẽ không vào model)
gen K = .
* Map event_time -> K (cap tại -3 và +5 để tránh ít obs)
forvalues k = -3/5 {
    if `k' == -1 continue   // bỏ k=-1 làm reference
    if `k' == -3 {
        replace K = -3 if event_time <= -3 & treated == 1
    }
    else if `k' == 5 {
        replace K = 5  if event_time >= 5  & treated == 1
    }
    else {
        replace K = `k' if event_time == `k' & treated == 1
    }
}
* Để TWFE chấp nhận, gán K=. cho never-treated (sẽ KHÔNG có dummies)
tabulate K, missing

* Tạo dummies cho mỗi K
forvalues k = -3/5 {
    if `k' == -1 continue
    local kabs = abs(`k')
    if `k' < 0 local kname "lead_`kabs'"
    else if `k' == 0 local kname "k0"
    else local kname "lag_`k'"
    gen es_`kname' = (K == `k')
}

* Chạy event study
reghdfe ln_emp es_lead_3 es_lead_2 es_k0 es_lag_1 es_lag_2 es_lag_3 es_lag_4 es_lag_5 pop_density, ///
        absorb(province_id year) vce(cluster province_id)
estimates store M3_ES

*===============================================================================
* 6. ĐỒ THỊ 2 — EVENT STUDY PLOT (đồ thị quan trọng nhất)
*===============================================================================
coefplot M3_ES, keep(es_*) vertical ///
    order(es_lead_3 es_lead_2 es_k0 es_lag_1 es_lag_2 es_lag_3 es_lag_4 es_lag_5) ///
    rename(es_lead_3 = "-3" es_lead_2 = "-2" es_k0 = "0" ///
           es_lag_1 = "+1" es_lag_2 = "+2" es_lag_3 = "+3" ///
           es_lag_4 = "+4" es_lag_5 = "+5") ///
    xline(2.5, lpattern(dash) lcolor(red)) ///
    yline(0, lcolor(gray)) ///
    title("Đồ thị 2: Event Study — Tác động chính sách theo thời gian") ///
    subtitle("Reference period: k = -1 (vạch đỏ: thời điểm áp dụng k=0)", size(small)) ///
    xtitle("Năm tương đối so với áp dụng chính sách (k)") ///
    ytitle("Hệ số β_k (log việc làm)") ///
    ciopts(recast(rcap) color(navy)) mcolor(navy) msymbol(O) msize(medlarge) ///
    scheme(s2color)
graph export plot2_event_study.png, replace width(1600)

*===============================================================================
* 7. ĐỒ THỊ 3 — Goodman-Bacon decomposition
*===============================================================================
bacondecomp ln_emp D, ddetail
* Output ra console: weights và DiD estimates cho từng loại 2x2
* Đồ thị tự động được vẽ bởi bacondecomp
graph export plot3_bacon_decomp.png, replace width(1600)

*===============================================================================
* 8. CALLAWAY-SANT'ANNA CSDID — estimator hiện đại
*===============================================================================
csdid ln_emp pop_density, ivar(province_id) time(year) gvar(g_treat) ///
      method(dripw) cluster(province_id) notyet

* Tổng hợp ATT theo nhóm và event-time
csdid_estat simple
csdid_estat group
csdid_estat event

* Đồ thị 4 — CSDID event study
* csdid_plot không nhận title()/scheme(): vẽ event study sau csdid_estat event
csdid_estat event
csdid_plot
graph export plot4_csdid.png, replace width(1600)

* Lưu ATT tổng hợp (hệ số tên ATT) để đưa vào bảng so sánh
csdid_estat simple, post
estimates store M4_CSDID

*===============================================================================
* 9. did_imputation (Borusyak-Jaravel-Spiess)
*===============================================================================
* did_imputation cần biến treatment ban đầu (event time)
gen g_clean = g_treat if g_treat > 0
did_imputation ln_emp province_id year g_clean, autosample ///
               fe(province_id year) cluster(province_id) ///
               horizons(0(1)5) pretrends(3) minn(0)
* Bỏ wtr(ln_emp): wtr() là trọng số tổng hợp hiệu ứng, không phải biến kết quả.
* minn(0): mỗi cohort chỉ có 4 tỉnh, mặc định minn(30) sẽ bỏ hết tau0-tau5.
estimates store M5_BJS

*===============================================================================
* 10. SO SÁNH 5 ESTIMATORS — bảng tổng hợp
*===============================================================================
estimates table M1_DiD2x2 M2_TWFE M3_ES M4_CSDID M5_BJS, ///
    keep(did_simple D es_k0 ATT tau0) ///
    b(%9.4f) se(%9.4f) stats(N) ///
    title("So sánh 5 estimators DiD — True β = 0.10")

*===============================================================================
* 11. ĐỒ THỊ 5 — COEFPLOT so sánh các estimators
*===============================================================================
coefplot ///
    (M1_DiD2x2, keep(did_simple) rename(did_simple = "DiD 2x2")) ///
    (M2_TWFE,   keep(D) rename(D = "TWFE")) ///
    (M3_ES,     keep(es_k0) rename(es_k0 = "Event Study k=0")) ///
    (M4_CSDID,  keep(ATT) rename(ATT = "CSDID Overall")) ///
    , vertical yline(0.10, lpattern(dash) lcolor(green)) ///
    title("Đồ thị 5: So sánh các estimators DiD") ///
    subtitle("Đường xanh: β thật = 0.10 trong DGP", size(small)) ///
    ytitle("Hệ số ước lượng (95% CI)") ///
    ciopts(recast(rcap)) mcolor(navy) msymbol(D) ///
    scheme(s2color)
graph export plot5_compare_estimators.png, replace width(1600)

*===============================================================================
* 12. XUẤT BẢNG kết quả ra Word
*===============================================================================
* esttab: lưu ý phiên bản mới Stata không cho 'star' + 'se' trong estimates table,
* nhưng esttab vẫn cho phép
ssc install estout, replace
esttab M1_DiD2x2 M2_TWFE M3_ES M4_CSDID M5_BJS using table_buoi5.rtf, replace ///
    b(%9.4f) se(%9.4f) star(* 0.10 ** 0.05 *** 0.01) ///
    keep(did_simple D es_k0 ATT tau0) ///
    mtitles("DiD 2x2" "TWFE" "Event Study k=0" "CSDID" "did_imputation") ///
    title("Bảng tổng hợp 5 estimators DiD - Buoi 5") ///
    addnotes("Robust SE clustered at province level. True ATT = 0.10.")

*===============================================================================
* 13. ROBUSTNESS — Sensitivity analysis à la Roth-Rambachan (HonestDiD)
*===============================================================================
* HonestDiD đã có bản Stata (chạy trên Stata thật), cài 1 lần:
* net install honestdid, from(https://raw.githubusercontent.com/mcaceresb/stata-honestdid/main) replace
* Sau event study ở mục 5 (2 hệ số trước, 6 hệ số sau, theo thứ tự trong e(b)):
*     estimates restore M3_ES
*     honestdid, pre(1/2) post(3/8) mvec(0(0.5)2)
* Pre-trends F-test sau event study:
estimates restore M3_ES
test es_lead_3 es_lead_2
display "Pre-trends F-test: nếu p > 0.10 → không bác bỏ parallel trends (cẩn trọng power)."

*===============================================================================
* 14. BÀI TẬP MỞ RỘNG (tự thực hành)
*===============================================================================
* (a) Heterogeneous treatment effects theo pop_density:
*     reghdfe ln_emp c.D##c.pop_density pop_density, absorb(province_id year) vce(cluster province_id)
*
* (b) Sun-Abraham 2021 với eventstudyinteract:
*     gen never = (g_treat == 0)
*     eventstudyinteract ln_emp es_lead_3-es_lag_5, ///
*         cohort(g_clean) control_cohort(never) ///
*         absorb(province_id year) vce(cluster province_id)
*
* (c) Long-run dynamic test:
*     test es_lag_4 es_lag_5  // tác động có duy trì không?
*
* (d) Placebo: gán g_treat ngẫu nhiên và chạy lại — nên thấy ATT ≈ 0

*===============================================================================
* GHI CHÚ CHO NCS:
*   1. Đồ thị BẮT BUỘC trong applied DiD hiện đại:
*      - Parallel trends visual (plot 1)
*      - Event study plot (plot 2 và plot 4)
*      - Coefficient comparison (plot 5)
*   2. Khi viết bài: báo cáo TẤT CẢ — DiD 2x2 + TWFE + CSDID + Bacon decomp.
*   3. Roth, Sant'Anna, Bilinski & Poe (2023, JoE) là survey 'must-read'.
*===============================================================================
* End of do-file
