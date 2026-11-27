* =============================================================================
* BẢN DÙNG TRÊN STATA WEB (27/11/2026), học phần QLY802
* Giữ nguyên bản gốc.
* Bộ sinh số ngẫu nhiên của Stata Web khác Stata nên số liệu mô phỏng lệch nhẹ;
* kết luận không đổi (RCT xấp xỉ 3, tự chọn xấp xỉ 4,8, kiểm soát X xấp xỉ 3).
* =============================================================================

* Buổi 1 - Mô phỏng kết quả tiềm năng: biết trước sự thật để kiểm phương pháp
clear all
set obs 5000
set seed 12345
gen X  = rnormal(0, 1)
gen U  = rnormal(0, 1)
gen Y0 = 2 + 1.5*X + U
gen Y1 = Y0 + 3 + 0.5*X
gen tau = Y1 - Y0
* Kịch bản A: gán ngẫu nhiên (RCT)
gen D_rct = runiform() < 0.5
gen Y_rct = D_rct*Y1 + (1-D_rct)*Y0
* Kịch bản B: tự chọn theo X (người có X cao dễ tham gia hơn)
gen D_sel = runiform() < invlogit(1.5*X)
gen Y_sel = D_sel*Y1 + (1-D_sel)*Y0
summarize tau
display "ATE that = " r(mean)
summarize tau if D_sel==1
display "ATT that (kich ban B) = " r(mean)
reg Y_rct D_rct, robust
reg Y_sel D_sel, robust
reg Y_sel D_sel X, robust
* Phan ra: khac biet quan sat = ATT + thien lech chon
summarize Y0 if D_sel==1
scalar m1 = r(mean)
summarize Y0 if D_sel==0
display "Thien lech chon = " m1 - r(mean)
