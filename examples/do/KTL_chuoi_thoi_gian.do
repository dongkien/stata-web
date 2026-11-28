* =============================================================================
* KINH TẾ LƯỢNG CHUỖI THỜI GIAN TRÊN STATA WEB
* Dữ liệu có sẵn trên trang:
*   phillips (Wooldridge): lạm phát và thất nghiệp Mỹ 1948-1996
*   wpi1 (Stata): chỉ số giá bán buôn Mỹ theo quý
*   lutkepohl2 (Stata): đầu tư, thu nhập, tiêu dùng Tây Đức theo quý
*   balance2 (Stata): tiêu dùng, đầu tư, sản lượng Mỹ theo quý
* Các phần: hồi quy chuỗi thời gian và tự tương quan phần dư, Newey-West và
* Prais-Winsten, nghiệm đơn vị, correlogram, ARIMA, VAR và hàm phản ứng xung,
* đồng liên kết và VEC.
* =============================================================================
clear all

* ---- 1. Đường Phillips tĩnh và kiểm định tự tương quan phần dư
bcuse phillips, clear nodesc
tsset year
regress inf unem
estat dwatson
estat bgodfrey, lags(1 2)
estat durbinalt
estat archlm

* ---- 2. Sai số chuẩn Newey-West và ước lượng Prais-Winsten
newey inf unem, lag(2)
prais inf unem
prais inf unem, corc

* ---- 3. Đường Phillips bổ sung kỳ vọng: biến trễ và sai phân
regress D.inf unem L.unem
regress inf L(1/2).inf unem

* ---- 4. Nghiệm đơn vị và correlogram
use wpi1, clear
dfuller ln_wpi, lags(4) trend
dfuller D.ln_wpi, lags(3)
pperron ln_wpi, trend
corrgram D.ln_wpi, lags(12)
ac D.ln_wpi, lags(20)

* ---- 5. Mô hình ARIMA
arima ln_wpi, arima(1,1,1)
arima D.ln_wpi, ar(1) ma(1 4)
estat ic

* ---- 6. VAR, nhân quả Granger và hàm phản ứng xung
use lutkepohl2, clear
varsoc dln_inv dln_inc dln_consump if qtr <= tq(1978q4), maxlag(4)
var dln_inv dln_inc dln_consump if qtr <= tq(1978q4), lags(1/2)
vargranger
varstable
irf create order1, set(myirf) step(8) replace
irf table oirf, impulse(dln_inc) response(dln_consump)
irf graph oirf, impulse(dln_inc) response(dln_consump)

* ---- 7. Đồng liên kết và mô hình hiệu chỉnh sai số (VEC)
use balance2, clear
vecrank y i c, lags(5)
vec y i c, lags(5) rank(1)
