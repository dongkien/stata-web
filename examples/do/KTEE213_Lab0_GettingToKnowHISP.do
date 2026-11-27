* =============================================================================
* KTEE213 Đánh giá tác động - Lab 0 - Getting to know HISP
* Bản đề bài cho Stata Web (không có đáp án). Dữ liệu: evaluation.dta (HISP,
* Gertler và cộng sự, Impact Evaluation in Practice, World Bank).
* Cách làm: viết mã dưới mỗi dòng "Your code", bấm Chạy tất cả (Ctrl+D).
* Để nộp log: bỏ dấu * ở dòng log using bên dưới, đổi YourName thành tên mình.
* =============================================================================
*
* Due: before Session 3. Deliverables: Lab0_YourName.do + Lab0_YourName.log.
*
* You are the data analyst of the HISP evaluation team. Before anyone estimates
* anything, you must know what is in the data.

version 17
clear all
capture log close
* log using Lab0_YourName.log, replace text

use evaluation.dta, clear

* -----------------------------------------------------------------------------
* 1. Open evaluation.dta. describe the dataset: how many observations, how many
* variables, what does one row represent?
* >>> Your code for task 1:


* -----------------------------------------------------------------------------
* 2. summarize out-of-pocket health expenditures (health_expenditures) and five
* household characteristics of your choice at baseline (round == 0).
* >>> Your code for task 2:


* -----------------------------------------------------------------------------
* 3. tabulate the treatment indicator treatment_locality. How many households
* live in treatment localities?
* >>> Your code for task 3:


* -----------------------------------------------------------------------------
* 4. One ttest: compare baseline health expenditures between treatment
* localities and the rest (by(treatment_locality)). Are the two groups similar
* before the program?
* >>> Your code for task 4:


* -----------------------------------------------------------------------------
* 5. In a comment, answer: why does question 4 matter? (Recall Session 2: the
* counterfactual.)
* >>> Your code for task 5:


* -----------------------------------------------------------------------------
* CHECK FIGURES
*
* - Observations: 19,827 (rows = household x survey round; 2 rounds).
* - Baseline mean health expenditures, whole sample: about 17.2 US$
* (eligible households only: about 14.5).
* - Your baseline ttest difference should be small (well under 1 US$) and not
* dramatic - that is the point.
*
* GOING DEEPER (OPTIONAL, NOT GRADED)
*
* histogram health_expenditures if round==0 - what does the distribution look
* like? Would the mean alone have told you this?

* log close
