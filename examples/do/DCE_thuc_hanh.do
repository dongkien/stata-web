* =====================================================================
* THỰC HÀNH THÍ NGHIỆM LỰA CHỌN RỜI RẠC (DCE) TRÊN STATA WEB
* Phần A: thiết kế phiếu (genfact, dcreate, blockdes, evaldes)
* Phần B: logit có điều kiện (clogit, cmclogit) và mức sẵn lòng chi trả (wtp)
* Phần C: logit hỗn hợp (mixlogit, mixlcov, mixlbeta, mixlpred)
* Phần D: mô hình lớp ẩn (lclogit2, lclogitpr2, lclogitcov2, lclogitwtp2, lclogitml2)
* Dữ liệu phần B-D: traindata (Huber và Train 2001), 100 người, mỗi người
* 12 tình huống lựa chọn, mỗi tình huống 4 nhà cung cấp điện.
* =====================================================================
clear all
set more off

* ---------------------------------------------------------------------
* PHẦN A. THIẾT KẾ PHIẾU DCE
* Bốn thuộc tính: giá (4 mức), hợp đồng (3 mức), công ty địa phương (2),
* công ty nổi tiếng (2). Mỗi tình huống có 2 phương án, 12 tình huống.
* ---------------------------------------------------------------------
matrix levmat = 4,3,2,2
genfact, levels(levmat)
rename (x1 x2 x3 x4) (gia hopdong diaphuong noitieng)
list in 1/6
count

* Hệ số tiên nghiệm: giá tuyến tính, các thuộc tính còn lại mã hóa giả.
* Lưu ý: dcreate xuất phát từ một thiết kế ngẫu nhiên. Bộ sinh số ngẫu nhiên
* của Stata Web khác Stata nên thiết kế cụ thể (và D-efficiency) có thể khác
* bản chạy trên Stata, dù thuật toán Fedorov cải biên và công thức như nhau.
matrix b = (-0.3, -0.2, -0.4, 0.5, 0.4)
dcreate gia i.hopdong i.diaphuong i.noitieng, nalt(2) nset(12) bmat(b) seed(2026)
list choice_set alt gia hopdong diaphuong noitieng in 1/6, sepby(choice_set)

* Chia thành 2 khối, mỗi người trả lời 6 tình huống
blockdes khoi, nblock(2) seed(2026)
tab choice_set khoi

* Đánh giá thiết kế theo một tiên nghiệm khác
matrix b0 = J(1,5,0)
evaldes gia i.hopdong i.diaphuong i.noitieng, bmat(b0)

* ---------------------------------------------------------------------
* PHẦN B. LOGIT CÓ ĐIỀU KIỆN
* ---------------------------------------------------------------------
use traindata, clear
describe
list in 1/8, sepby(gid)

* Mỗi tình huống có đúng một phương án được chọn
bysort gid: egen tong = total(y)
tab tong
drop tong

clogit y price contract local wknown tod seasonal, group(gid)
estimates store CL

* Tỷ số chênh
clogit y price contract local wknown tod seasonal, group(gid) or

* Sai số chuẩn cụm theo người trả lời (mỗi người trả lời nhiều tình huống)
clogit y price contract local wknown tod seasonal, group(gid) vce(cluster pid)

* Xác suất dự báo và tỷ lệ dự báo trúng
quietly clogit y price contract local wknown tod seasonal, group(gid)
predict phat, pc1
predict xb, xb
bysort gid: egen pmax = max(phat)
gen trung = (phat == pmax) & y == 1
bysort gid: egen trung_g = max(trung)
egen alt_dau = tag(gid)
summarize trung_g if alt_dau

* Mức sẵn lòng chi trả (WTP) = -beta_k / beta_gia, tính bằng nlcom
nlcom (wtp_contract: -_b[contract]/_b[price]) (wtp_local: -_b[local]/_b[price]) ///
      (wtp_wknown: -_b[wknown]/_b[price])

* Lệnh wtp của Hole: phương pháp delta, Fieller và Krinsky-Robb
* (Krinsky-Robb dùng số ngẫu nhiên nên khoảng tin cậy hơi khác bản Stata)
wtp price contract local wknown tod seasonal
wtp price contract local wknown tod seasonal, fieller
wtp price contract local wknown, krinsky reps(1000) seed(123)

* Cùng mô hình theo khung choice model (cmset, cmclogit)
bysort gid: gen alt = _n
cmset gid alt
cmclogit y price contract local wknown tod seasonal, noconstant

* ---------------------------------------------------------------------
* PHẦN C. LOGIT HỖN HỢP (hệ số ngẫu nhiên, rút Halton)
* ---------------------------------------------------------------------
use traindata, clear
mixlogit y price, group(gid) id(pid) rand(contract local wknown tod seasonal) nrep(50)
estimates store MXL

* Kiểm định LR: logit hỗn hợp so với logit có điều kiện
lrtest MXL CL, force

* WTP trung bình từ logit hỗn hợp
nlcom (wtp_contract: -_b[contract]/_b[price]) (wtp_local: -_b[local]/_b[price])

* Tỷ lệ người có hệ số dương với công ty địa phương
display "Pr(b_local > 0) = " normal(_b[Mean:local]/abs(_b[SD:local]))

* Hệ số theo từng người (trung bình hậu nghiệm) và xác suất dự báo
mixlbeta contract local, saving(beta_tung_nguoi) replace nrep(50)
mixlpred p_mxl, nrep(50)
summarize p_mxl if y == 1

* Hệ số giá phân phối log chuẩn: đổi dấu giá để hệ số dương và đặt biến
* này cuối danh sách rand(), vì ln(1) áp cho biến cuối cùng
gen mprice = -price
mixlogit y, group(gid) id(pid) rand(contract local wknown tod seasonal mprice) ln(1) nrep(50)

* Hệ số ngẫu nhiên tương quan
mixlogit y price tod seasonal, group(gid) id(pid) rand(contract local wknown) corr nrep(50)
mixlcov
mixlcov, sd

* Xem các hệ số theo từng người đã lưu
use beta_tung_nguoi, clear
summarize contract local

* ---------------------------------------------------------------------
* PHẦN D. MÔ HÌNH LỚP ẨN
* ---------------------------------------------------------------------
use traindata, clear

* Chọn số lớp theo BIC
forvalues c = 2/4 {
    quietly lclogit2 y, rand(price contract local wknown tod seasonal) id(pid) group(gid) nclasses(`c') seed(88)
    display "Số lớp = `c'   ll = " %10.3f e(ll) "   BIC = " %10.3f e(bic) "   CAIC = " %10.3f e(caic)
}

lclogit2 y, rand(price contract local wknown tod seasonal) id(pid) group(gid) nclasses(3) seed(88)
matrix start = e(b)

* Xác suất thuộc lớp và xác suất lựa chọn
lclogitpr2 cp, cp
lclogitpr2 pr, pr
summarize cp1 cp2 cp3 pr

* Trung bình, phương sai, hiệp phương sai của hệ số giữa các lớp
lclogitcov2 price contract local wknown

* Ước lượng hợp lý cực đại trực tiếp để có sai số chuẩn
lclogitml2 y, rand(price contract local wknown tod seasonal) id(pid) group(gid) nclasses(3) from(start)

* WTP theo từng lớp (kèm sai số chuẩn bằng nlcom)
lclogitwtp2, cost(price)
