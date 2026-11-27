* =============================================================================
* DAS604 Suy diễn nhân quả (ThS BECONAN), mã minh họa chương 5: DID, dữ liệu lò đốt rác Kiel và McClain (1995).
* Dữ liệu kielmc.csv (Kiel và McClain 1995, qua bộ dữ liệu của Wooldridge).
* =============================================================================

clear all
set more off
import delimited "kielmc.csv", clear
* DiD 2x2 qua hoi quy tuong tac
regress rprice i.y81##i.nearinc
* them bien kiem soat tien xu ly
regress rprice i.y81##i.nearinc age c.age#c.age rooms area land
