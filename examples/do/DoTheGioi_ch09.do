* =============================================================================
* Sách "Đo thế giới: Kinh tế lượng dành cho bé Ran", chương 9.
* Mã các khối Stata trong chương. Dữ liệu luong.dta, luongmei.dta là bộ dữ liệu tổng hợp
* của sách (do gen_data.do sinh bằng Stata), nên số liệu ra giống trong sách.
* =============================================================================

* ===== ch09 =====
use "luong.dta", clear
use "luong.dta", clear
summarize luong hoc kinhnghiem nu tuoi
regress luong hoc kinhnghiem
estimates store thuong
regress luong hoc kinhnghiem, vce(robust)
estimates store vung
ssc install estout, replace
esttab thuong vung, b(3) se(3) ///
    star(* 0.10 ** 0.05 *** 0.01) ///
    mtitles("SE thường" "SE vững") label
regress luong hoc kinhnghiem
estat hettest
estat imtest, white
regress luong hoc kinhnghiem
rvfplot, yline(0)
* Stata KHONG co cong tac bat robust mac dinh toan cuc;
* thoi quen an toan la LUON tu them , vce(robust) (hoac , robust) vao moi lenh:
regress luong hoc kinhnghiem i.nu, vce(robust)
