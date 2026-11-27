* =============================================================================
* Sách "Đo thế giới: Kinh tế lượng dành cho bé Ran", chương 7.
* Mã các khối Stata trong chương. Dữ liệu luong.dta, luongmei.dta là bộ dữ liệu tổng hợp
* của sách (do gen_data.do sinh bằng Stata), nên số liệu ra giống trong sách.
* =============================================================================

* ===== ch07 =====
use "luong.dta", clear
summarize luong hoc kinhnghiem tuoi
tabulate nu
regress luong hoc i.nu
regress luong hoc ib1.nu
regress luong c.hoc##i.nu
margins nu, dydx(hoc)
regress luong hoc i.vung
testparm i.vung
regress luong c.hoc##i.nu c.kinhnghiem##i.nu
testparm i.nu 1.nu#c.hoc 1.nu#c.kinhnghiem
