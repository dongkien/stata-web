* =============================================================================
* BẢN DÙNG TRÊN STATA WEB (27/11/2026), học phần QLY802
* Sửa so với bản gốc để chạy trọn trên Stata thật (Stata 19) và Stata Web:
*  - psmatch2 không lưu ATT vào e(): ATT kernel được in và ghi vào chú thích bảng esttab.
*  - esttab: rename(r1vs0.D D) keep(D) thay cho keep(ATE:r1vs0.D ...).
*  - single_treatment_graphs: dùng các tùy chọn đúng của gói synth_runner.
*  - Vòng bỏ từng tỉnh: tính gap qua matrix gapm và dùng capture noisily,
*    vì capture { } nuốt cả output nên bản gốc không in ra gì.
* Lưu ý Stata Web: trọng số synth tối ưu bằng Nelder-Mead nên hiệu ứng lệch khoảng 0,004.
* =============================================================================

*===============================================================================
* HỌC PHẦN: ĐÁNH GIÁ TÁC ĐỘNG CHÍNH SÁCH - TS QLKT 1B - FTU
* BUỔI 7: Propensity Score Matching & Synthetic Control Method
*
* Tác giả: TS. Đỗ Ngọc Kiên   ·   Ngày: 20/05/2026
*
* Mục tiêu do-file:
*   PHẦN A — PSM (psm_export_support.dta)
*     1. Ước lượng propensity score
*     2. Kiểm tra common support (ĐỒ THỊ 1)
*     3. Matching 1:1 NN, 1:3 NN (teffects psmatch — Abadie-Imbens SE)
*     4. Kernel matching (psmatch2)
*     5. Balance test (pstest, ĐỒ THỊ 2)
*     6. HTE theo subgroup
*   PHẦN B — SCM (scm_danang_smart.dta)
*     7. synth — synthetic Đà Nẵng (ĐỒ THỊ 3: treated vs synth)
*     8. Gap plot (ĐỒ THỊ 4)
*     9. Placebo permutation test với synth_runner (ĐỒ THỊ 5)
*     10. Leave-one-out donor sensitivity
*     11. In-time placebo
*===============================================================================

version 15
clear all
set more off

* (Chạy 1 lần)
* ssc install psmatch2,    replace
* (pstest đi kèm psmatch2, không cần cài riêng)
* ssc install synth,       replace
* net install synth_runner, from(https://raw.githubusercontent.com/bquistorff/synth_runner/master/) replace
* ssc install estout,      replace

*===============================================================================
* PHẦN A — PSM
*===============================================================================
use "psm_export_support.dta", clear
summarize lnY D age sales_pre export_pre ngoai_ngu tax_paid, sep(0)
tabulate D

* Spec 0: OLS naive — sẽ thiên lệch lên
regress lnY D age sales_pre i.sector export_pre ngoai_ngu tax_paid, vce(robust)
estimates store M0_OLS

*--- Bước 1: Ước lượng propensity score ---*
logit D age sales_pre i.sector export_pre ngoai_ngu tax_paid
predict pscore, pr

* ĐỒ THỊ 1 — Common support
twoway (hist pscore if D==1, color(red%30) width(0.02)) ///
       (hist pscore if D==0, color(blue%30) width(0.02)), ///
    legend(order(1 "Treated" 2 "Control")) ///
    title("Đồ thị 1: Common support — phân phối p(X)") ///
    subtitle("Cần overlap tốt giữa 2 nhóm", size(small)) ///
    xtitle("Propensity score") ytitle("Density")
graph export plot1_common_support.png, replace width(1600)

*--- Bước 2: 1:1 NN matching (Abadie-Imbens SE) ---*
teffects psmatch (lnY) (D age sales_pre i.sector export_pre ngoai_ngu tax_paid), ///
    atet nneighbor(1) generate(match_id)
estimates store M1_NN1

*--- Bước 3: 1:3 NN ---*
teffects psmatch (lnY) (D age sales_pre i.sector export_pre ngoai_ngu tax_paid), ///
    atet nneighbor(3)
estimates store M2_NN3

*--- Bước 4: Kernel matching với psmatch2 ---*
psmatch2 D age sales_pre i.sector export_pre ngoai_ngu tax_paid, ///
    outcome(lnY) kernel common
* psmatch2 không lưu ATT vào e() nên không đưa vào esttab; in và giữ lại để ghi chú bảng
display "ATT kernel = " %6.3f r(att) "   SE (chưa hiệu chỉnh PS ước lượng) = " %6.3f r(seatt)
local att_k : display %6.3f r(att)
local se_k  : display %6.3f r(seatt)

*--- Bước 5: Balance test ---*
pstest age sales_pre export_pre ngoai_ngu tax_paid, both label graph
graph export plot2_balance_psm.png, replace width(1600)

*--- Bước 6: HTE theo size_category ---*
forvalues k = 1/3 {
    display _newline "*** HTE: size_category = `k' ***"
    capture noisily teffects psmatch (lnY) (D age sales_pre i.sector export_pre ngoai_ngu tax_paid) ///
        if size_category == `k', atet nneighbor(1)
}

*--- Bước 7: PSM + DiD (Heckman-Ichimura-Todd 1997) ---*
* Cần có biến outcome trước can thiệp; ở đây dùng sales_pre như proxy
* gen lnY_diff = lnY - log(sales_pre)
* teffects psmatch (lnY_diff) (D age i.sector export_pre ngoai_ngu tax_paid), atet

*--- Xuất bảng so sánh PSM ---*
esttab M0_OLS M1_NN1 M2_NN3 using table_psm_buoi7.rtf, replace ///
    b(%9.3f) se(%9.3f) star(* 0.10 ** 0.05 *** 0.01) ///
    rename(r1vs0.D D) keep(D) ///
    mtitles("OLS" "PSM 1:1 NN" "PSM 1:3 NN") ///
    title("Bảng PSM - Buoi 7") ///
    addnotes("True ATT = 0.16." "PSM Kernel (psmatch2): ATT = `att_k' (SE `se_k').")

*===============================================================================
* PHẦN B — SCM
*===============================================================================
use "scm_danang_smart.dta", clear
tsset province_id year

* Mô tả: Đà Nẵng vs các tỉnh khác
preserve
    collapse (mean) ln_gdp, by(treated year)
    twoway (line ln_gdp year if treated==1, lcolor(red) lwidth(thick)) ///
           (line ln_gdp year if treated==0, lcolor(blue)), ///
        xline(2018, lpattern(dash) lcolor(black)) ///
        legend(order(1 "Đà Nẵng" 2 "Trung bình tỉnh khác")) ///
        title("Pre-look: Đà Nẵng vs các tỉnh khác") ///
        xtitle("Năm") ytitle("ln GDP/capita")
    graph export plot0_pre_look.png, replace width(1600)
restore

*--- Bước 8: synth ---*
synth ln_gdp ///
    pop fdi_pre education_pre infra_index export_share ///
    ln_gdp(2010(1)2017), ///
    trunit(1) trperiod(2018) ///
    figure keep(synth_results, replace)
* trunit(1) = Đà Nẵng; trperiod(2018) = year treated start
* Tự động xuất đồ thị treated vs synthetic
graph export plot3_synth_path.png, replace width(1600)

*--- Bước 9: ĐỒ THỊ 4 — Gap plot (treated - synthetic) ---*
use synth_results.dta, clear
gen gap = _Y_treated - _Y_synthetic
twoway (line gap _time), ///
    xline(2018, lpattern(dash) lcolor(red)) ///
    yline(0, lcolor(gray)) ///
    title("Đồ thị 4: Gap Đà Nẵng − Synthetic") ///
    subtitle("Vùng sau 2018 = tác động chính sách Smart City", size(small)) ///
    xtitle("Năm") ytitle("Y_treated − Y_synthetic")
graph export plot4_gap.png, replace width(1600)

*--- Bước 10: Placebo permutation test với synth_runner ---*
use "scm_danang_smart.dta", clear
tsset province_id year
synth_runner ln_gdp pop fdi_pre education_pre infra_index export_share ///
    ln_gdp(2010(1)2017), ///
    trunit(1) trperiod(2018) gen_vars
* p-value tính tự động (placebo trên mỗi donor)

* ĐỒ THỊ 5 — Placebo plot
* single_treatment_graphs vẽ hai đồ thị (raw và effects); xuất đồ thị effects
single_treatment_graphs, trlinediff(0) do_color(gs12) ///
    raw_gname(scm_raw) effects_gname(scm_effects)
graph export plot5_placebo.png, name(scm_effects) replace width(1600)

*--- Bước 11: Leave-one-out donor sensitivity ---*
* Bỏ từng donor một và chạy lại
forvalues i = 2/30 {
    * capture { } nuốt cả output của display, nên dùng capture noisily
    capture noisily {
        preserve
            drop if province_id == `i'
            quietly synth ln_gdp pop fdi_pre education_pre infra_index export_share ///
                ln_gdp(2010(1)2017), trunit(1) trperiod(2018) nofig
            matrix gapm = e(Y_treated) - e(Y_synthetic)
            display "Bỏ tỉnh `i': gap 2023 = " %6.3f gapm[14,1]
        restore
    }
}

*===============================================================================
* GHI CHÚ:
*   1. ĐỒ THỊ BẮT BUỘC: 5 đồ thị trong applied PSM/SCM paper:
*      - Common support (PSM)
*      - Balance plot (PSM)
*      - Treated vs Synthetic (SCM)
*      - Gap plot (SCM)
*      - Placebo plot (SCM)
*   2. PSM dùng teffects psmatch để có Abadie-Imbens 2006 SE.
*   3. SCM dùng synth_runner cho permutation test tự động.
*===============================================================================
* End of do-file
