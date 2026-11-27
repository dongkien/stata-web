* =============================================================================
* Sách "Đo thế giới: Kinh tế lượng dành cho bé Ran", chương 4.
* Mã các khối Stata trong chương. Dữ liệu luong.dta, luongmei.dta là bộ dữ liệu tổng hợp
* của sách (do gen_data.do sinh bằng Stata), nên số liệu ra giống trong sách.
* =============================================================================

* ===== ch04 =====
use "luong.dta", clear
use "luong.dta", clear

* Nhìn qua dữ liệu cho quen mặt
summarize luong hoc kinhnghiem tuoi

* Mô hình lành mạnh: chỉ học và kinh nghiệm
regress luong hoc kinhnghiem
estimates store lanh
* Mô hình BỆNH: thêm tuổi vào cạnh kinh nghiệm
regress luong hoc kinhnghiem tuoi
estimates store benh
* Tương quan giữa các biến giải thích
correlate hoc kinhnghiem tuoi
* Chạy lại mô hình bệnh rồi gọi vif NGAY SAU đó
regress luong hoc kinhnghiem tuoi
vif
* Bỏ tuoi đi, giữ lại kinhnghiem
regress luong hoc kinhnghiem
vif
