* =============================================================================
* DAS604 Suy diễn nhân quả (ThS BECONAN), mã minh họa chương 7 và 10: RDD bầu cử Thượng viện Mỹ; phân tích độ nhạy sensemakr.
* Dữ liệu senate.csv (Cattaneo, Frandsen và Titiunik 2015) và card.csv (Card 1995).
* Sửa so với bản gốc: sensemakr viết đủ danh sách biến (bản gốc báo lỗi trên Stata 19).
* =============================================================================

clear all
set more off

di "===== CH7: RDD senate ====="
import delimited "senate.csv", clear
rdrobust vote margin, c(0)
rddensity margin, c(0)

di "===== CH7: kiem do vung bang thong ====="
rdrobust vote margin, c(0) h(8.9)
rdrobust vote margin, c(0) h(35.6)

di "===== CH10: sensemakr card ====="
import delimited "card.csv", clear
regress lwage educ exper expersq black south smsa reg661-reg668
* sensemakr cần danh sách biến đầy đủ (dạng "sensemakr, treat()" báo lỗi varlist required trên Stata)
sensemakr lwage educ exper expersq black south smsa reg661-reg668, treat(educ)
