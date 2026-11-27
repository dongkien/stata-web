* =============================================================================
* KTEE213 Đánh giá tác động - Lab 2 - Randomized promotion as an instrument (Session 4)
* Bản đề bài cho Stata Web (không có đáp án). Dữ liệu: evaluation.dta (HISP,
* Gertler và cộng sự, Impact Evaluation in Practice, World Bank).
* Cách làm: viết mã dưới mỗi dòng "Your code", bấm Chạy tất cả (Ctrl+D).
* Để nộp log: bỏ dấu * ở dòng log using bên dưới, đổi YourName thành tên mình.
* =============================================================================
*
* Due: before Session 6. Deliverables: Lab2_YourName.do + Lab2_YourName.log.
*
* Scenario: HISP is open to everyone, but a random subset of localities received a
* promotion campaign (promotion_locality). Enrollment under this scenario is
* enrolled_rp. Promotion nudges enrollment but does not itself affect health
* spending - the classic instrument.

version 17
clear all
capture log close
* log using Lab2_YourName.log, replace text

use evaluation.dta, clear
global controls age_hh age_sp educ_hh educ_sp female_hh indigenous hhsize ///
    dirtfloor bathroom land hospital_distance

* -----------------------------------------------------------------------------
* 1. ITT. At follow-up, ttest health_expenditures, by(promotion_locality).
* This is the intention-to-treat effect. Why is it "diluted"?
* >>> Your code for task 1:


* -----------------------------------------------------------------------------
* 2. First stage. ttest enrolled_rp, by(promotion_locality): how much does
* promotion raise enrollment? (This is the compliance rate difference.)
* >>> Your code for task 2:


* -----------------------------------------------------------------------------
* 3. LATE by hand. Divide ITT by the first stage in a comment. Which special
* group of households does this number describe? (Compliers.)
* >>> Your code for task 3:


* -----------------------------------------------------------------------------
* 4. 2SLS. ivregress 2sls health_expenditures (enrolled_rp =
* promotion_locality) if round==1, first. Compare with your hand calculation.
* >>> Your code for task 4:


* -----------------------------------------------------------------------------
* 5. Re-run 2SLS adding the household controls. Report the estimate.
* >>> Your code for task 5:


* -----------------------------------------------------------------------------
* 6. In a comment: state the two key assumptions (relevance, exclusion) in HISP
* language. Which one can you test, which one can you only argue?
* >>> Your code for task 6:


* -----------------------------------------------------------------------------
* CHECK FIGURES
*
* - ITT: -3.87 US$; first stage: 0.4078.
* - LATE by hand: -3.87 / 0.4078 = -9.49; 2SLS: -9.50; with controls -9.74
* (Gertler 2e, pp. 108-109).

* log close
