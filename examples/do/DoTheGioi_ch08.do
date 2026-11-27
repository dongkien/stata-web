* =============================================================================
* Sách "Đo thế giới: Kinh tế lượng dành cho bé Ran", chương 8.
* Mã các khối Stata trong chương. Dữ liệu luong.dta, luongmei.dta là bộ dữ liệu tổng hợp
* của sách (do gen_data.do sinh bằng Stata), nên số liệu ra giống trong sách.
* =============================================================================

* ===== ch08 =====
use "luong.dta", clear
use "luong.dta", clear
summarize luong hoc kinhnghiem nu tuoi
correlate hoc kinhnghiem
* Mô hình ngắn: chỉ có hoc, bỏ sót kinhnghiem
regress luong hoc, vce(robust)
estimates store m_thieu
* Mô hình đủ: thêm kinhnghiem
regress luong hoc kinhnghiem, vce(robust)
estimates store m_du
ssc install estout, replace   // chỉ cài một lần
esttab m_thieu m_du, ///
    b(3) se(3) star(* 0.10 ** 0.05 *** 0.01) ///
    mtitles("Thiếu KN" "Có KN") label
* Đưa proxy cho năng lực bẩm sinh
regress luong hoc kinhnghiem diemtest, vce(robust)
