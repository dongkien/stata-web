* =============================================================================
* KINH TẾ LƯỢNG NỀN TẢNG TRÊN STATA WEB: ví dụ với dữ liệu Wooldridge
* Dữ liệu: bcuse (dữ liệu của sách Wooldridge, Introductory Econometrics),
* có sẵn trên trang nên không cần tải về.
* Các phần: hồi quy và chẩn đoán, kiểm định phi tuyến, so sánh mô hình,
* hồi quy phân vị, logit và hiệu ứng biên, IV với GMM, mô phỏng Monte Carlo,
* bootstrap.
* Lưu ý: số ngẫu nhiên (mô phỏng, bootstrap) không trùng chuỗi của Stata,
* nên phần 7 và 8 cho kết quả gần nhưng không giống hệt Stata.
* =============================================================================
clear all
set seed 2026

* ---- 1. Hồi quy tiền lương và chẩn đoán
bcuse wage1, clear nodesc
regress lwage educ exper tenure
estat hettest
estat hettest, rhs iid
estat ovtest
estat vif
predict yhat
predict lev, leverage
predict cd, cooksd
predict rst, rstudent
summarize lev cd rst
count if cd > 4/e(N) & !missing(cd)
regress lwage educ exper tenure, vce(robust)

* ---- 2. Kiểm định phi tuyến: số năm kinh nghiệm cho lương cao nhất
regress lwage educ c.exper##c.exper tenure
nlcom (exper_max: -_b[exper]/(2*_b[c.exper#c.exper]))
testnl _b[educ]/_b[tenure] = 4

* ---- 3. So sánh hai mô hình lồng nhau
regress lwage educ exper tenure female
estimates store full
regress lwage educ exper tenure
estimates store small
lrtest full small

* ---- 4. Hồi quy phân vị
qreg lwage educ exper tenure
qreg lwage educ exper tenure, quantile(.9)

* ---- 5. Logit: quyết định tham gia lực lượng lao động của phụ nữ
bcuse mroz, clear nodesc
logit inlf nwifeinc educ exper kidslt6 age
margins, dydx(*)
margins, dydx(*) atmeans

* ---- 6. Biến công cụ: lợi suất của học vấn
ivregress 2sls lwage exper (educ = motheduc fatheduc), first
ivregress gmm lwage exper (educ = motheduc fatheduc)
estat overid

* ---- 7. Mô phỏng Monte Carlo: OLS không chệch
capture program drop olssim
program define olssim, rclass
    syntax [, n(integer 50)]
    drop _all
    quietly set obs `n'
    gen x = rnormal()
    gen y = 1 + 2*x + rnormal()
    quietly regress y x
    return scalar b = _b[x]
end
simulate b=r(b), reps(500) nodots: olssim, n(50)
summarize b
histogram b, normal

* ---- 8. Bootstrap sai số chuẩn
bcuse wage1, clear nodesc
bootstrap, reps(200): regress lwage educ exper tenure
estat bootstrap, percentile
