* =============================================================================
* Sách "Đo thế giới: Kinh tế lượng dành cho bé Ran", chương 2.
* Mã các khối Stata trong chương. Dữ liệu luong.dta, luongmei.dta là bộ dữ liệu tổng hợp
* của sách (do gen_data.do sinh bằng Stata), nên số liệu ra giống trong sách.
* =============================================================================

* ===== ch02 =====
use "luong.dta", clear
* Mở dữ liệu và xem nhanh các biến
use "luong.dta", clear
summarize luong hoc
* Hồi quy đơn: luong theo hoc
regress luong hoc
*       luong | Coef.   Std. Err.    t    P>|t|
* ------------+----------------------------------
*         hoc | 0.500   0.060      8.33   0.000
*       _cons | 5.000   0.420     11.90   0.000
*
* R-squared = 0.42
* Lấy ra từng hệ số đã ước lượng
display "Do doc beta1 = " _b[hoc]
display "Diem khoi dau beta0 = " _b[_cons]
display "R-squared = " e(r2)

* Du doan luong cho nguoi hoc 16 nam
display "Luong du doan (hoc=16) = " _b[_cons] + _b[hoc]*16
* Gia tri khop yhat va phan du u
predict yhat
predict u, resid

* Kiem chung tinh chat dai so cua OLS
summarize u                   /* trung binh phan du ~ 0 */
correlate u hoc               /* phan du khong tuong quan voi hoc */
* Dam may cham + duong khop nhat
twoway (scatter luong hoc) (lfit luong hoc), ///
    title("Luong theo so nam hoc") ///
    ytitle("Luong (trieu dong)") ///
    xtitle("So nam di hoc")
