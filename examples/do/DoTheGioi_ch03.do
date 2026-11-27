* =============================================================================
* Sách "Đo thế giới: Kinh tế lượng dành cho bé Ran", chương 3.
* Mã các khối Stata trong chương. Dữ liệu luong.dta, luongmei.dta là bộ dữ liệu tổng hợp
* của sách (do gen_data.do sinh bằng Stata), nên số liệu ra giống trong sách.
* =============================================================================

* ===== ch03 =====
use "luong.dta", clear
use "luong.dta", clear
summarize luong hoc kinhnghiem
regress luong hoc
regress luong hoc kinhnghiem
regress luong hoc kinhnghiem
estat ic
display "R2 = " e(r2) "   Adj R2 = " e(r2_a)
