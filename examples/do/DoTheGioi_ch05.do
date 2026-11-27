* =============================================================================
* Sách "Đo thế giới: Kinh tế lượng dành cho bé Ran", chương 5.
* Mã các khối Stata trong chương. Dữ liệu luong.dta, luongmei.dta là bộ dữ liệu tổng hợp
* của sách (do gen_data.do sinh bằng Stata), nên số liệu ra giống trong sách.
* =============================================================================

* ===== ch05 =====
use "luong.dta", clear
use "luong.dta", clear

* Hồi quy lương theo học và kinh nghiệm
regress luong hoc kinhnghiem
* Khoảng tin cậy 99% (chặt hơn → rộng hơn)
regress luong hoc kinhnghiem, level(99)
* Mô hình đầy đủ
regress luong hoc kinhnghiem nu

* Kiểm định F: hoc VÀ kinhnghiem CÙNG bằng 0?
test hoc kinhnghiem
* Kiểm định riêng hệ số hoc bằng 0 (một ràng buộc)
test hoc
* Hiệu ứng kết hợp: 4 năm học + 2 năm kinh nghiệm
lincom 4*hoc + 2*kinhnghiem

* Kiểm định hệ số hoc có bằng một giá trị cụ thể (vd 0,3) không
lincom hoc - 0.3
