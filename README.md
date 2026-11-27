# Stata Web

> **Tác giả bản gốc:** ý tưởng và toàn bộ nền tảng Stata Web (bộ thông dịch do-file, engine ước lượng, giao diện) do
> **Bùi Đức Thịnh** xây dựng: https://github.com/buiducthinh4869/stata-web (khởi tạo 25/11/2026).
> Kho này là bản phát triển tiếp (fork) với sự đồng ý của tác giả, xem [NOTICE.md](NOTICE.md).
> Khi dùng hoặc trích dẫn, xin ghi công tác giả bản gốc, xem [CITATION.cff](CITATION.cff).

Mô phỏng Stata chạy hoàn toàn trong trình duyệt (Python/Pyodide), phục vụ giảng dạy các phương pháp suy diễn nhân quả: RCT, IV, DID (TWFE, didregress, csdid, sdid), PSM (psmatch2, teffects, kmatch), RDD (rdrobust, rdplot, rddensity), SCM (synth2).
Ngoài ra có các mô hình phi tuyến poisson, nbreg, ppmlhdfe, tobit, ologit/oprobit, mlogit và các lệnh dữ liệu decode, split, tsfill, fillin, contract, winsor2.

**Dùng ngay:** bản gốc https://buiducthinh4869.github.io/stata-web/ · bản phát triển tiếp https://dongkien.github.io/stata-web/

## Bổ sung trong bản phát triển tiếp (27/11/2026)
- Do-file học phần QLY802 (Đánh giá tác động chính sách, TS): `QLY802_buoi1`, `buoi5` (DID, event study), `buoi6` (RDD),
  `buoi7` (PSM, SCM), `buoi9` (độ vững) cùng dữ liệu. Mỗi file ghi ở đầu những chỗ đã sửa so với bản gốc của học phần;
  tất cả đã chạy trọn trên Stata MP 19 và trên trang này.
- Lệnh mới: `bacondecomp`, `did_imputation` (kể cả `pretrends()`), `synth_runner` và `single_treatment_graphs`,
  `ddml` (mô hình partial, learner `reg`), `psacalc delta`, `csdid_estat` (kèm `post`), `continue`,
  `local x : display ...`, `` `r(name)' ``, phép cộng, trừ, nhân ma trận, `synth, keep()` và `e(Y_treated)`, `e(Y_synthetic)`.
- Sửa lỗi: `rdrobust, fuzzy()` trước đây bị bỏ qua (ra kết quả RD sắc); `capture noisily { }` trước đây bị bỏ qua cả khối;
  `else`/`else if` viết trên một dòng trước đây bị bỏ qua; `csdid` có biến kiểm soát nay báo rõ là chưa dùng biến kiểm soát.
- Sửa thêm (đợt 1, thử trên học liệu các học phần KTEE213, DAS604, "Đo thế giới", TMQT nâng cao):
  dải biến `x1-x5` và ký tự đại diện `x*` trong lệnh ước lượng (trước đây báo "not found");
  `margins` sau `logit`/`probit` nay tính theo xác suất Pr() như Stata (trước đây dùng dự báo tuyến tính nên
  hiệu ứng biên sai), thêm `dydx(*)`, nhiều biến trong `dydx()` và chênh lệch rời rạc cho biến nhân tố;
  `import delimited, stringcols()` (trước đây bị bỏ qua); `lincom` có hằng số (`lincom x - 0.3`);
  `testparm` với số hạng tương tác (`1.nu#c.hoc`); `estat imtest [, white]`; lệnh `table` kiểu Stata 17
  (`statistic()`, `nototals`, cả cú pháp cũ `contents()`).
- Đối chiếu với Stata MP 19: `bacondecomp`, `did_imputation`, `psacalc`, `rdrobust` (cả fuzzy), `rddensity`, `pstest`
  khớp tới chữ số hiển thị; `ddml` lệch nhẹ do chia fold ngẫu nhiên; `synth`/`synth_runner` lệch khoảng 0,004 do tối ưu V.

- Mở một thư mục trên máy (Chrome/Edge) để `use`, `save`, `graph export`, `esttab using`, `outreg2`, `log using` đọc/ghi trực tiếp.
- Trình duyệt khác: kéo thả file lên, tải kết quả về (từng file hoặc .zip).
- Dữ liệu không rời khỏi máy người dùng.

## Giới hạn
- Hỗ trợ khoảng 210 lệnh có trong bộ do-file mẫu (thư mục `examples/do`), không phải toàn bộ Stata.
- Bộ sinh số ngẫu nhiên khác Stata: dữ liệu mô phỏng bằng `rnormal`/`runiform` cho kết quả gần nhưng không trùng từng chữ số.
- `teffects psmatch`: sai số chuẩn theo Abadie–Imbens (2006), chưa hiệu chỉnh cho propensity score ước lượng (AI 2016).
- `kmatch`: băng thông theo quy tắc pair-matching, sai số chuẩn coi trọng số là cố định.
- `ppmlhdfe`: chưa hỗ trợ `d()`/`predict`; `margins` chưa hỗ trợ sau poisson, nbreg, tobit, ologit, mlogit.
- `synth2`: tối ưu hóa V bằng Nelder–Mead; trọng số có thể lệch nhẹ so với Stata.

## Phát triển
- Engine: `py/stata/` (thông dịch do-file, quản lý dữ liệu, ước lượng, đồ thị). `py/rdpkg/`: phần tính toán của gói rdrobust/rddensity (GPL-3.0, Calonico, Cattaneo, Farrell, Titiunik; Cattaneo, Jansson, Ma).
- Chạy thử một do-file trên máy: `python3 tests/run_do.py examples/do/RDD_sample_dofile.do /tmp/work`
- Sau khi sửa engine: `python3 tools_build.py` để tạo lại `py.zip`.
