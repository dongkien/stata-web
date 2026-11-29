* =============================================================================
* ƯỚC LƯỢNG BAYES CHO MÔ HÌNH DSGE TRÊN STATA WEB
* Phần 1: AR(1) viết dưới dạng DSGE, tăng trưởng sản lượng Mỹ (usmacro2),
*         hai prior cho {rho}: đều trên (-1, 1) và beta(50,50)
* Phần 2: chẩn đoán chuỗi, kiểm định khoảng, hàm của tham số, so sánh hai
*         prior bằng log hợp lý biên (Laplace-Metropolis)
* Phần 3: bayes: regress trên dữ liệu auto
* Lưu ý: bộ sinh số ngẫu nhiên của trang khác Stata, nên các con số chỉ gần
* Stata trong phạm vi sai số Monte Carlo (cột MCSE), không trùng từng chữ số.
* Chuỗi ở đây ngắn (5.000 lần rút) để chạy nhanh trên trình duyệt.
* =============================================================================
clear all
use usmacro2, clear

* ---- 1. prior đều: posterior gần với ước lượng hợp lý cực đại
dsge (y = z) (F.z = {rho}*z, state), nolog
bayes, prior({rho}, uniform(-1,1)) rseed(17) mcmcsize(5000) burnin(2500) ///
       saving(sim_deu, replace) : dsge (y = z) (F.z = {rho}*z, state)
estimates store deu
matrix pm = e(mean)
display "trung bình posterior của rho = " %6.4f pm[1,1] "   tỷ lệ chấp nhận = " %5.3f e(arate)

* ---- 2. chẩn đoán chuỗi và suy diễn
bayesstats ess
bayesgraph diagnostics {rho}
bayestest interval {rho}, lower(0.25) upper(0.45)
* hàm của tham số: hệ số nhân dài hạn 1/(1 - rho)
bayesstats summary {rho} (nhan: 1/(1-{rho}))

* ---- 3. prior beta(50,50) chặt quanh 0,5: posterior bị kéo về phía prior
bayes, prior({rho}, beta(50,50)) rseed(17) mcmcsize(5000) burnin(2500) ///
       saving(sim_beta, replace) : dsge (y = z) (F.z = {rho}*z, state)
estimates store beta
bayesstats ic deu beta

* ---- 4. bayes: regress, prior mặc định normal(0,10000) và igamma(.01,.01)
sysuse auto, clear
bayes, rseed(17) mcmcsize(5000) : regress mpg weight
bayesstats summary
