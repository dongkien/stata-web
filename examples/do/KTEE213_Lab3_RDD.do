* =============================================================================
* KTEE213 Đánh giá tác động - Lab 3 - Regression discontinuity (Session 6)
* Bản đề bài cho Stata Web (không có đáp án). Dữ liệu: evaluation.dta (HISP,
* Gertler và cộng sự, Impact Evaluation in Practice, World Bank).
* Cách làm: viết mã dưới mỗi dòng "Your code", bấm Chạy tất cả (Ctrl+D).
* Để nộp log: bỏ dấu * ở dòng log using bên dưới, đổi YourName thành tên mình.
* =============================================================================
*
* Due: before Session 8. Deliverables: Lab3_YourName.do + Lab3_YourName.log + three graphs
* (rule, jump, density).
*
* HISP eligibility uses a poverty index: households with poverty_index below 58
* are eligible. Households just below and just above the cutoff are nearly
* identical - except for the program. That discontinuity is your identification.

version 17
clear all
capture log close
* log using Lab3_YourName.log, replace text

use evaluation.dta, clear
global controls age_hh age_sp educ_hh educ_sp female_hh indigenous hhsize ///
    dirtfloor bathroom land hospital_distance

* -----------------------------------------------------------------------------
* 1. See the rule. scatter enrolled poverty_index if round==0 &
* treatment_locality==1 (or twoway with binned means). Is the rule sharp?
* >>> Your code for task 1:


* -----------------------------------------------------------------------------
* 2. Plot the outcome. Scatter follow-up health_expenditures against
* poverty_index for treatment localities; add linear fits on each side of 58
* (lfit ... if poverty_index<58 and >=58). Describe the jump at the cutoff.
* >>> Your code for task 2:


* -----------------------------------------------------------------------------
* 3. Estimate. Generate povmin58 = poverty_index - 58. Run
* regress health_expenditures i.eligible##c.povmin58 <controls> if round==1 &
* treatment_locality==1 where <controls> is the standard household set from
* Lab 1. The coefficient on 1.eligible is the RDD impact at the cutoff.
* >>> Your code for task 3:


* -----------------------------------------------------------------------------
* 4. In a comment: to whom does this estimate apply? Why can it differ from the
* RCT's -10.14 even when both are right? (External vs internal validity.)
* >>> Your code for task 4:


* -----------------------------------------------------------------------------
* 5. Manipulation check. histogram poverty_index if round==0, width(1) - do
* you see bunching just below 58? Why would bunching be a problem?
* >>> Your code for task 5:


* -----------------------------------------------------------------------------
* CHECK FIGURES
*
* - RDD impact at the cutoff: -9.03 (SE 0.43) (Gertler 2e, pp. 122-123).
*
* GOING DEEPER (OPTIONAL)
*
* ssc install rdrobust, then rdrobust health_expenditures poverty_index if
* round==1 & treatment_locality==1, c(58). Local nonparametric estimate; note the
* sign convention (crossing the cutoff upward means losing eligibility).

* log close
