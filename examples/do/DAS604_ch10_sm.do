* =============================================================================
* DAS604 Suy diễn nhân quả (ThS BECONAN), mã minh họa chương 10: phân tích độ nhạy với biến gây nhiễu không quan sát (sensemakr).
* Dữ liệu card.csv (Card 1995). Cinelli và Hazlett (2020).
* =============================================================================

clear all
set more off
import delimited "card.csv", clear
sensemakr lwage educ exper expersq black south smsa reg661 reg662 reg663 reg664 reg665 reg666 reg667 reg668, treat(educ)
