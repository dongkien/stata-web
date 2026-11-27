* =============================================================================
* KTEE213 Đánh giá tác động - Lab 1 - RCT: balance and impact (Session 3)
* Bản đề bài cho Stata Web (không có đáp án). Dữ liệu: evaluation.dta (HISP,
* Gertler và cộng sự, Impact Evaluation in Practice, World Bank).
* Cách làm: viết mã dưới mỗi dòng "Your code", bấm Chạy tất cả (Ctrl+D).
* Để nộp log: bỏ dấu * ở dòng log using bên dưới, đổi YourName thành tên mình.
* =============================================================================
*
* Due: before Session 5. Deliverables: Lab1_YourName.do + Lab1_YourName.log.
*
* HISP was randomly assigned across localities: 100 winner localities enrolled
* eligible households, comparison localities did not. You will check that the
* randomization "worked" and then estimate the program's impact.

version 17
clear all
capture log close
* log using Lab1_YourName.log, replace text

use evaluation.dta, clear
global controls age_hh age_sp educ_hh educ_sp female_hh indigenous hhsize ///
    dirtfloor bathroom land hospital_distance

* -----------------------------------------------------------------------------
* 1. Balance at baseline. For eligible households at round == 0, run ttest
* of health_expenditures, age_hh, educ_hh, hhsize, dirtfloor,
* poverty_index by treatment_locality. Present the results as one comment
* block: variable, mean T, mean C, difference, significant or not (5%)?
* >>> Your code for task 1:


* -----------------------------------------------------------------------------
* 2. In a comment: what would have worried you here, and why does good balance
* support the internal validity of the RCT?
* >>> Your code for task 2:


* -----------------------------------------------------------------------------
* 3. Impact, simple. For eligible households at follow-up (round == 1), run
* ttest health_expenditures, by(treatment_locality); then the equivalent
* regression regress health_expenditures treatment_locality with
* cluster(locality_identifier). Why cluster at the locality level?
* >>> Your code for task 3:


* -----------------------------------------------------------------------------
* 4. Impact, multivariate. Add the household controls
* (age_hh age_sp educ_hh educ_sp female_hh indigenous hhsize dirtfloor bathroom
* land hospital_distance). Does the estimate move much? Should it, in a
* well-run RCT?
* >>> Your code for task 4:


* -----------------------------------------------------------------------------
* 5. Policy call. HISP is scaled up if it cuts expenditures by at least
* 10 US$. In one comment: your estimate, its 95% CI, your recommendation.
* >>> Your code for task 5:


* -----------------------------------------------------------------------------
* CHECK FIGURES
*
* - Simple RCT impact: -10.14 US$ (Gertler 2e, p. 84).
* - With controls: about -10.01.
* - Baseline balance: differences small, mostly insignificant.

* log close
