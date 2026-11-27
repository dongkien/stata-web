* =============================================================================
* Sách "Đo thế giới: Kinh tế lượng dành cho bé Ran", chương 1.
* Mã các khối Stata trong chương. Dữ liệu luong.dta, luongmei.dta là bộ dữ liệu tổng hợp
* của sách (do gen_data.do sinh bằng Stata), nên số liệu ra giống trong sách.
* =============================================================================

* ===== ch01 =====
use "luongmei.dta", clear
* Mở file .dta có sẵn
use "luongmei.dta", clear

* Nếu dữ liệu ở dạng CSV thì nhập bằng:
* import delimited "luongmei.csv", clear

* Xem cấu trúc: có bao nhiêu biến, kiểu gì
describe
* Trung bình, độ lệch chuẩn, nhỏ nhất, lớn nhất của từng biến
summarize luong hoc kinhnghiem tuoi
* In 5 dòng đầu để hình dung dữ liệu trông ra sao
list luong hoc kinhnghiem in 1/5
* Vẽ phân bố của lương
histogram luong, percent ///
    title("Phân bố lương tháng") ///
    xtitle("Lương (triệu đồng)") ytitle("Phần trăm")
* Rải đám mây: luong trên trục dọc, hoc trên trục ngang
twoway scatter luong hoc, ///
    title("Lương theo số năm đi học") ///
    xtitle("Số năm đi học") ytitle("Lương (triệu đồng)")
