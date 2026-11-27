* =============================================================================
* KTEE213 Đánh giá tác động - Lab 4 - Difference-in-differences (Session 7)
* Bản đề bài cho Stata Web (không có đáp án). Dữ liệu: evaluation.dta (HISP,
* Gertler và cộng sự, Impact Evaluation in Practice, World Bank).
* Cách làm: viết mã dưới mỗi dòng "Your code", bấm Chạy tất cả (Ctrl+D).
* Để nộp log: bỏ dấu * ở dòng log using bên dưới, đổi YourName thành tên mình.
* =============================================================================
*
* Due: before Session 9. Deliverables: Lab4_YourName.do + Lab4_YourName.log.
*
* Now pretend randomization never happened. In treatment localities some households
* enrolled, others did not. Comparing them directly is biased (Lab 1 taught you
* why). DiD removes the time-invariant part of that bias.

version 17
clear all
capture log close
* log using Lab4_YourName.log, replace text

use evaluation.dta, clear

* -----------------------------------------------------------------------------
* 1. Four means. Within treatment localities, compute mean
* health_expenditures for enrolled and non-enrolled, at baseline and
* follow-up (table enrolled round, stat(mean health_expenditures) or four
* summarize calls). Put the 2x2 table in a comment.
* >>> Your code for task 1:


* -----------------------------------------------------------------------------
* 2. DiD by hand. In the comment: (follow-up - baseline) for enrolled, the same
* for non-enrolled, and the difference of the two differences.
* >>> Your code for task 2:


* -----------------------------------------------------------------------------
* 3. Regression version. regress health_expenditures enrolled##round if
* treatment_locality==1, cluster(locality_identifier). Find your hand-computed
* number in the output. Which coefficient is it?
* >>> Your code for task 3:


* -----------------------------------------------------------------------------
* 4. In a comment: state the parallel trends assumption in HISP language. Is it
* testable with two rounds? What extra data would make it more credible?
* >>> Your code for task 4:


* -----------------------------------------------------------------------------
* 5. Connect. The before-after estimate (Session 2) was -6.65; the non-enrolled
* changed by +1.51. Show how these two numbers produce your DiD estimate.
* >>> Your code for task 5:


* -----------------------------------------------------------------------------
* CHECK FIGURES
*
* - DiD impact: -8.16 US$ (Gertler 2e, pp. 139-140); interaction coefficient
* 1.enrolled#1.round = -8.16, non-enrolled trend 1.round = +1.51.

* log close
