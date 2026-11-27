* =============================================================================
* KTEE213 Đánh giá tác động - Lab 5 - Matching on observables (Session 8)
* Bản đề bài cho Stata Web (không có đáp án). Dữ liệu: evaluation.dta (HISP,
* Gertler và cộng sự, Impact Evaluation in Practice, World Bank).
* Cách làm: viết mã dưới mỗi dòng "Your code", bấm Chạy tất cả (Ctrl+D).
* Để nộp log: bỏ dấu * ở dòng log using bên dưới, đổi YourName thành tên mình.
* =============================================================================
*
* Due: before Session 10. Deliverables: Lab5_YourName.do +
* Lab5_YourName.log. Requires ssc install psmatch2 (once).
*
* Last identification strategy: for every enrolled household, find non-enrolled
* "statistical twins" with the same observable characteristics, then compare
* outcomes. The key leap of faith: selection on observables.

version 17
clear all
capture log close
* log using Lab5_YourName.log, replace text

use evaluation.dta, clear
global controls age_hh age_sp educ_hh educ_sp female_hh indigenous hhsize ///
    dirtfloor bathroom land hospital_distance

* -----------------------------------------------------------------------------
* 1. Who enrolls? logit enrolled <controls> if round==1 with the standard
* household control set. Which three characteristics predict enrollment most
* strongly? What does that tell you about who selects into HISP?
* >>> Your code for task 1:


* -----------------------------------------------------------------------------
* 2. Match. psmatch2 enrolled <controls> if round==1,
* outcome(health_expenditures) common logit. Report the ATT.
* >>> Your code for task 2:


* -----------------------------------------------------------------------------
* 3. Check overlap. psgraph after psmatch2. Is there common support? What
* would poor overlap mean for the ATT?
* >>> Your code for task 3:


* -----------------------------------------------------------------------------
* 4. Balance after matching. pstest <controls> - are the matched groups
* balanced on observables?
* >>> Your code for task 4:


* -----------------------------------------------------------------------------
* 5. In a comment: contrast matching's key assumption with DiD's. Give one story
* (an unobservable) that would bias matching here but not the RCT.
* >>> Your code for task 5:


* -----------------------------------------------------------------------------
* 6. Wrap-up. One comment block: list all six HISP estimates
* you have produced in Labs 1-5 plus before-after (-6.65) and naive
* enrolled-vs-non (-14.46). Which would you trust, in what order, and why?
* >>> Your code for task 6:


* -----------------------------------------------------------------------------
* CHECK FIGURES
*
* - ATT from psmatch2 with this specification: about -9.9 US$. The book reports
* -9.95 with its exact matching setup (Gertler 2e, pp. 152-153) - small
* specification differences move the number slightly; the policy conclusion does
* not change.
* - Naive comparison for contrast: -14.46; with regression controls -9.98.

* log close
