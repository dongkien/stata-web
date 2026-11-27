* =============================================================================
* DAS604 Suy diễn nhân quả (ThS BECONAN), mã minh họa chương 6: IV, lợi suất giáo dục của Card (1995).
* Dữ liệu card.csv (Card 1995, NLS Young Men, qua bộ dữ liệu của Wooldridge).
* =============================================================================

clear all
set more off
import delimited "card.csv", clear
global C exper expersq black south smsa reg661-reg668
quietly regress lwage educ $C
display "OLS educ = " _b[educ]
ivregress 2sls lwage (educ = nearc4) $C
estat firststage
