* =============================================================================
* MÔ HÌNH DSGE TRÊN STATA WEB
* Phần 1: mô hình RBC phi tuyến, hiệu chỉnh tham số bằng dsgenl, solve
* Phần 2: mô hình Tân Keynes tuyến tính, ước lượng bằng dsge trên dữ liệu Mỹ
*         (usmacro2, ví dụ trong tài liệu [DSGE] của Stata)
* Lưu ý: ước lượng dsge có thể lệch Stata ở chữ số thứ 6-7 do sai số làm
* tròn của Hessian số.
* =============================================================================
clear all

* ---- 1. RBC: hiệu chỉnh, trạng thái dừng, ổn định, ma trận chính sách, IRF
* dsgenl cần một biến quan sát và dữ liệu đã tsset, kể cả khi chỉ giải mô hình
set obs 80
gen time = _n
tsset time
gen y = 1 + 0.01*sin(_n/5)

dsgenl (1/c = {beta=0.96}*(1/F.c)*(1 - {delta=0.05} + {alpha=0.35}*F.y/F.k)) ///
       ({chi=7.2303}*n^{phi=1}*c = (1-{alpha})*y/n)                         ///
       (y = z*k^{alpha}*n^(1-{alpha}))                                      ///
       (F.k = (1-{delta})*k + y - c)                                        ///
       (ln(F.z) = {rho=0.9}*ln(z)),                                         ///
       observed(y) unobserved(c n) exostate(z) endostate(k) solve noidencheck
estat steady
estat stable
estat policy
irf set rbc_irf, replace
irf create base, step(40) replace
irf graph irf, irf(base) impulse(z) response(y c n)

* ---- 2. Tân Keynes: ước lượng hợp lý cực đại bằng bộ lọc Kalman
use usmacro2, clear
constraint 1 _b[beta]=0.96
dsge (p = {beta}*F.p + {kappa}*x)                                    ///
     (x = F.x -(r - E(F.p) - g), unobserved)                         ///
     (r = {psi}*p + u)                                               ///
     (F.u = {rhou}*u, state)                                         ///
     (F.g = {rhog}*g, state),                                        ///
     from(psi=1.5) constraint(1)
estat policy
estat transition
irf set nk_irf, replace
irf create nk, step(20) replace
irf table irf, impulse(u) response(p x r)
