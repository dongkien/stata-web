* =============================================================================
* Sách "Đo thế giới: Kinh tế lượng dành cho bé Ran", chương 6.
* Mã các khối Stata trong chương. Dữ liệu luong.dta, luongmei.dta là bộ dữ liệu tổng hợp
* của sách (do gen_data.do sinh bằng Stata), nên số liệu ra giống trong sách.
* =============================================================================

* ===== ch06 =====
use "luong.dta", clear
* Kiểm tra log dùng được (lương phải dương)
summarize luong

* Tạo biến log tự nhiên của lương
generate lwage = ln(luong)

* Hồi quy log-level
regress lwage hoc kinhnghiem, vce(robust)
generate ltuoi = ln(tuoi)
regress lwage ltuoi, vce(robust)
* Cách 1: tự tạo biến bình phương
generate kn2 = kinhnghiem^2
regress lwage hoc kinhnghiem kn2, vce(robust)

* Cách 2 (khuyến nghị): dùng cú pháp tương tác cho biến liên tục
regress lwage hoc c.kinhnghiem##c.kinhnghiem, vce(robust)
margins, at(kinhnghiem=(0(5)40))
marginsplot
regress lwage c.hoc##i.nu c.kinhnghiem##c.kinhnghiem, vce(robust)
margins nu, dydx(hoc)
