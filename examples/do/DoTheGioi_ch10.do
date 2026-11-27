* =============================================================================
* Sách "Đo thế giới: Kinh tế lượng dành cho bé Ran", chương 10.
* Mã các khối Stata trong chương. Dữ liệu luong.dta, luongmei.dta là bộ dữ liệu tổng hợp
* của sách (do gen_data.do sinh bằng Stata), nên số liệu ra giống trong sách.
* =============================================================================

* ===== ch10 =====
use "luong.dta", clear
* Xác nhận biến đúng là nhị phân 0/1
tab dau

* Hồi quy logit: xác suất đậu phụ thuộc học vấn, kinh nghiệm, giới tính
logit dau hoc kinhnghiem i.nu, vce(robust)
* Tác động biên trung bình: thay đổi xác suất đậu (đơn vị xác suất)
margins, dydx(*)
* Khai báo dữ liệu bảng
xtset id year

* Hồi quy hiệu ứng cố định (within)
xtreg luong hoc kinhnghiem, fe
* Ước lượng FE rồi RE, lưu lại để so sánh
xtreg luong hoc kinhnghiem, fe
estimates store fe
xtreg luong hoc kinhnghiem, re
estimates store re

* Kiểm định Hausman: bác bỏ H0 -> nên dùng FE
hausman fe re
* 2SLS: hoc là biến nội sinh, khoangcach là công cụ
ivregress 2sls luong kinhnghiem (hoc = khoangcach), vce(robust)

* Kiểm tra sức mạnh công cụ ở chặng 1
estat firststage
