# Stata Web

> **Tác giả bản gốc:** ý tưởng và toàn bộ nền tảng Stata Web (bộ thông dịch do-file, engine ước lượng, giao diện) do
> **Bùi Đức Thịnh** xây dựng: https://github.com/buiducthinh4869/stata-web (khởi tạo 25/11/2026).
> Kho này là bản phát triển tiếp (fork) với sự đồng ý của tác giả, xem [NOTICE.md](NOTICE.md).
> Khi dùng hoặc trích dẫn, xin ghi công tác giả bản gốc, xem [CITATION.cff](CITATION.cff).
>
> Bản phát triển tiếp này dùng để giảng dạy và hỗ trợ người học của TS. Đỗ Ngọc Kiên, Trưởng khoa Kinh tế liên ngành,
> Trường Kinh tế và Quản lý công, Trường Đại học Ngoại thương. Không phục vụ mục đích thương mại.

Mô phỏng Stata chạy hoàn toàn trong trình duyệt (Python/Pyodide), phục vụ giảng dạy các phương pháp suy diễn nhân quả: RCT, IV, DID (TWFE, didregress, csdid, sdid), PSM (psmatch2, teffects, kmatch), RDD (rdrobust, rdplot, rddensity), SCM (synth2).
Ngoài ra có các mô hình phi tuyến poisson, nbreg, ppmlhdfe, tobit, ologit/oprobit, mlogit và các lệnh dữ liệu decode, split, tsfill, fillin, contract, winsor2.

**Dùng ngay:** bản gốc https://buiducthinh4869.github.io/stata-web/ · bản phát triển tiếp https://stata.econ.plus/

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
- Đợt 2 (27/11/2026): thêm học liệu ba học phần và sách
  - `KTEE213_Lab0-5`: đề bài lab học phần Đánh giá tác động (ĐH), chỉ có câu hỏi và mã khởi đầu, không có đáp án.
  - `DAS604_*`: mã minh họa học phần Suy diễn nhân quả (ThS BECONAN), chương 1-3, 5, 6, 7, 10.
  - `DoTheGioi_ch01-10`: mã các chương sách "Đo thế giới: Kinh tế lượng dành cho bé Ran".
  - Lệnh mới `sensemakr` (Cinelli và Hazlett 2020: R2yd.x, RV_q, RV_qa); `ivregress ..., first`.
  - Sửa `xtreg, re`: sai số chuẩn nay dùng phương sai phần dư của hồi quy GLS như Stata (trước lệch khoảng 1%).
  - Danh sách do-file mẫu nhóm theo học phần; link `?ex=<tên>` mở thẳng một do-file
    (ví dụ `https://stata.econ.plus/?ex=KTEE213_Lab1_RCT`).
  - Dữ liệu mẫu chỉ tải khi do-file cần tới, không tải hết khi mở trang.
- Đợt nền tảng kinh tế lượng (28/11/2026), mỗi lệnh đối chiếu với Stata MP 19:
  - Lập trình và mô phỏng: `program define ... end` (rclass, eclass), `args`, `syntax`, `marksample`, `markout`,
    `gettoken`, `tokenize`, `return`/`ereturn` (scalar, local, matrix, post, display), `simulate`, `bootstrap`
    (kể cả `cluster()`), `jackknife`, `statsby`, `estat bootstrap`.
  - Chẩn đoán hồi quy: `predict` sau `regress` với `stdp`, `stdf`, `leverage`, `cooksd`, `rstandard`, `rstudent`,
    `dfbeta()`; lệnh `dfbeta`; `avplot`, `avplots`, `lvr2plot`, `rvpplot`; `testnl`, `nlcom`, `lrtest`;
    `estat hettest` có `varlist`, `rhs`, `iid`, `fstat`.
  - Mô hình: `qreg`, `bsqreg`, `sqreg`, `iqreg`, `rreg`; `xtreg, mle`; `ivregress liml` và `ivregress gmm`
    (`wmatrix()`, `igmm`, `estat overid` với J của Hansen).
  - Thống kê: `sdtest`, `sdtesti`, `robvar`, `spearman`, `ktau`, `anova`, `ttesti`, `prtesti`, `centile`, `proportion`,
    `inspect`, `drawnorm`, `power onemean/twomeans`.
  - Dữ liệu: `bcuse` với khoảng 60 bộ dữ liệu Wooldridge có sẵn; `sysuse auto`, `sysuse lifeexp`, `webuse nlswork`.
  - Sửa lỗi cho kết quả sai mà không báo: `margins, atmeans` bị bỏ qua; `xtreg, mle` chạy thành GLS;
    `ivregress gmm` và `liml` thực ra chạy 2SLS; `estat hettest, rhs` bị bỏ qua tùy chọn; `program define` chạy luôn
    thân chương trình; `margins` với biến không khai báo nhân tố; toán tử `D.` ở biến phụ thuộc.
  - Định dạng: hàm `%w.0g` viết lại theo đúng quy tắc của Stata (khớp 1.152 giá trị thử); bảng ANOVA của `regress`,
    tiêu đề các lệnh ML theo bố cục Stata 19, `return list` đủ 16 chữ số, nhãn tương tác `c.x#c.x`, cột Beta.
  - Do-file minh họa `KTL_nentang_wooldridge`; trang `gioi-thieu.html` (lời giới thiệu và hướng dẫn sử dụng).
- Đợt chuỗi thời gian (28/11/2026), mỗi lệnh đối chiếu với Stata MP 19:
  - Sau hồi quy: `estat dwatson`, `estat bgodfrey`, `estat durbinalt`, `estat archlm`; `newey`, `prais` (`corc`,
    `twostep`, `rhotype()`, `vce(robust)`), `rolling`.
  - Đơn biến: `dfuller`, `pperron`, `dfgls`, `kpss`, `corrgram`, `ac`, `pac`, `wntestq`, `tsfilter hp/bk/cf/bw`,
    `tssmooth ma/exponential`; `arima` (exact ML bằng Kalman filter, `sarima()`, ARMAX, `predict ..., dynamic()`,
    `estat aroots`), `arch` (ARCH/GARCH).
  - Đa biến: `var`, `varsoc`, `vargranger`, `varlmar`, `varstable`, `varnorm`, `irf create/table/graph`,
    `fcast compute/graph`, `vecrank`, `vec`.
  - Sửa lỗi cho kết quả sai mà không báo: `unem` và `L.unem` trong cùng một lệnh bị coi là trùng nên biến trễ bị bỏ;
    `S4.x` bị tính thành sai phân bậc 4. Thêm cú pháp `L(0/2).x`, hàm ngày `tq()`, `tm()`, `td()`; tệp .dta đã
    `tsset` tự được nhận; bảng hệ số nhóm biến trễ theo kiểu Stata (`L1.`, `L2.`); `estat ic` có `ll(null)`.
  - Dữ liệu chuỗi thời gian của Stata: `wpi1`, `lutkepohl2`, `balance2`, `air2`, `friedman2`, `rdinc`.
  - Do-file minh họa `KTL_chuoi_thoi_gian`.
- Đợt lệnh cơ bản bổ sung (28/11/2026), đối chiếu với Stata MP 19:
  - Hàm ngày tháng `date()`, `mdy()`, `year()`, `month()`, `day()`, `dow()`, `quarter()`, `week()`, `mofd()`, `qofd()`,
    `dofm()`, `dofq()`, `monthly()`, `quarterly()`; định dạng `%td` (kể cả `%tdDD/NN/CCYY`), `%tm`, `%tq`, `%th`, `%ty`;
    `regexr()`, `regexs()`, `invnorm()`, `binomial()`, `Fden()`, `tden()`, `poisson()`...
  - Quản lý dữ liệu: `joinby`, `cross`, `xpose`, `stack`, `separate`, `recast`, `move`, `aorder`, `mkspline`, `numlabel`,
    `labelbook`, `char`, `infile`, `infix`, `input` khi đã có dữ liệu, `putexcel`, `xttab`, `xttrans`.
  - Thống kê và đồ thị: `total`, `ratio`, `tabi`, `bitest`, `esize`, `sfrancia`, `stem`, `lv`, `cumul`, `ladder`, `gladder`,
    `boxcox`, `lowess`, `graph pie`, `graph dot`, `dotplot`; sau hồi quy `predictnl`, `contrast`, `pwcompare`, `cnsreg`, `mvreg`.
  - Sửa lỗi: `anova` sai Partial SS khi không cân bằng hoặc có ô trống; `logit`/`probit` báo lỗi khi có dự báo hoàn hảo;
    `tabulate` hai chiều (nhãn biến, độ rộng cột, tách khối, thống kê chỉ khi có tùy chọn); `describe`; `xtset, clear`;
    nhãn tương tác dài trong bảng hệ số; `forvalues` với bước thập phân; số trong macro 16 chữ số như Stata.
  - Môi trường trình duyệt: `numpy.linalg.inv/solve/cholesky` của Pyodide trả NaN thay vì báo lỗi với ma trận suy biến;
    engine bọc lại cho giống Python thường. `nnls` của scipy trong Pyodide không hội tụ ở bài toán trọng số synth;
    trên trình duyệt engine dùng bộ giải tập hoạt động chính xác cho bài toán trọng số synth (Python thường vẫn dùng
    nnls như bản đã đối chiếu Stata); do-file synth vốn treo trên trang nay chạy xong. Bộ chạy `tests/pyodide/runall.mjs`
    chạy toàn bộ do-file mẫu trong Pyodide để so với Python thường.
- Đợt DSGE (28/11/2026): `dsgenl` (trạng thái dừng, tuyến tính hóa log, giải Klein/QZ, kiểm Blanchard-Kahn,
  `solve` hoặc ước lượng ML qua Kalman filter), `dsge` tuyến tính (`unobserved`, `state`, `E(F.x)`), `constraint`,
  `estat steady/stable/policy/transition/covariance`, `irf` sau DSGE, dữ liệu `usmacro2`, `rates2`. Ba lab `dsgenl, solve`
  khớp Stata MP 19 từng dòng; ước lượng `dsge` trên usmacro2 lệch ở chữ số thứ 6-7 do Hessian số của Stata chịu
  nhiễu làm tròn. Do-file minh họa `KTL_dsge`.
- Đợt mata rút gọn (28/11/2026): khối `mata` / `mata:` ... `end` và dòng `mata: lệnh`; gán, `for`, `while`,
  `do...while`, `if/else`, toán tử ma trận và toán tử có dấu hai chấm, chỉ số `A[i,j]`, `A[|...|]`, số phức;
  `printf`, `sprintf`; các hàm ma trận thường dùng (`J`, `I`, `rows`, `cols`, `colsum`, `luinv`, `invsym`, `cholesky`,
  `lusolve`, `det`, `eigensystem`, `symeigensystem`, `geigensystem`...), `st_matrix`, `st_numscalar`, `st_local`,
  `st_data`; đợt bổ sung thêm `function` (truyền tham chiếu), `st_store`/`st_addobs`/`st_addvar`/`st_view`, `cross`, `svd`,
  `invvech`, `select`, các hàm phân phối, `optimize()` (d0/d1/d2, nr/bfgs/dfp, chép theo thuật toán của Stata).
  Cách in lại lệnh và in ma trận theo đúng Stata. Sáu lab có mata của sách DSGE khớp Stata MP 19 trừ
  dòng dùng số ngẫu nhiên. Cùng đợt: in lại khối `if/else` ở cấp ngoài cùng, ngắt dòng `display` dài ở cột 79,
  `list, noobs clean`, các giá trị `c()` như Stata/MP 19, lệnh `about`; `matrix list` in như Stata 19 (chữ
  symmetric và nửa dưới với ma trận đối xứng, dòng tên phương trình, một độ rộng cột, chia khối theo bề ngang).
- Đợt Bayes (29/11/2026): tiền tố `bayes[, options]:` cho `dsge`, `dsgenl` và `regress`.
  - Prior theo đúng tham số hóa của Stata: `uniform(a,b)`, `normal(m,phương sai)`, `lognormal()`, `beta(a,b)`,
    `gamma(hình dạng, tỷ lệ)`, `igamma(hình dạng, tỷ lệ)`, `exponential()`, `chi2()`, `tdistribution()`, `cauchy()`,
    `laplace()`, `pareto()`, `flat`, `jeffreys`; prior mặc định như Stata (độ lệch chuẩn cú sốc DSGE
    `igamma(.01,.01)`, hệ số hồi quy `normal(0,10000)`, `{sigma2}` `igamma(.01,.01)`); tham số cấu trúc DSGE
    bắt buộc có prior; giá trị đầu là trung bình prior như `_dsgebayes.ado`.
  - Tùy chọn `mcmcsize()`, `burnin()`, `thinning()`, `rseed()`, `initial()`, `block()`, `saving()`, `clevel()`, `hpd`,
    `dots`, `igammaprior()`, `normalprior()`, `adaptation()`, `scale()`, `covariance()`, `dryrun`, `nomodelsummary`.
  - Thuật toán Metropolis-Hastings bước ngẫu nhiên thích nghi theo Methods and formulas của `bayesmh`: một khối
    cho mọi tham số DSGE, hệ số hồi quy một khối và `{sigma2}` một khối; thích nghi mỗi 100 lần lặp, tỷ lệ chấp nhận
    đích 0,44 (một tham số) và 0,234 (nhiều tham số), dừng khi mọi khối nằm trong sai số 0,01 của đích.
  - Bảng kết quả, Model summary và các ghi chú như Stata 19; `e(mean)`, `e(sd)`, `e(mcse)`, `e(median)`, `e(cri)`,
    `e(Cov)`, `e(ess)`, `e(init)`, `e(lml_lm)`, `e(dic)`, `e(arate)`...; tệp mô phỏng `saving()` cùng cấu trúc với Stata
    (`eq0_p1`, `_frequency`, `_loglikelihood`, `_logposterior`).
  - Hậu ước lượng: `bayesstats summary` (cả biểu thức `(ten: ...)`), `bayesstats ess`, `bayesstats ic`
    (DIC, log hợp lý biên Laplace-Metropolis, hệ số Bayes), `bayestest interval`,
    `bayesgraph diagnostics/trace/histogram/kdensity/ac/cusum`, `estimates store` (cần `saving()` như Stata).
  - Đối chiếu Stata MP 19: hàm hợp lý DSGE, trung bình, độ lệch chuẩn, MCSE, trung vị, khoảng tin cậy (cả HPD), ESS,
    log hợp lý biên và DIC tính trên chuỗi mô phỏng của chính Stata khớp Stata tới chữ số hiển thị; chuỗi của trang
    khác chuỗi của Stata vì bộ sinh số ngẫu nhiên khác, nên kết quả Bayes chỉ gần Stata trong sai số Monte Carlo.
  - Hàm hợp lý cho MCMC được viết lại cho nhanh (hệ số cấu trúc dạng mã biên dịch sẵn, khử các phương trình tĩnh
    trước QZ, hiệp phương sai dừng với mẫu ngắn, bộ lọc Kalman chuyển sang dạng dừng rồi tính bằng tích chập):
    15.000 lần lặp của lab Chương 10 sách DSGE mất khoảng 9 giây trên trình duyệt.
  - Cùng đợt: `kdensity` có trọng số, `n()`, `generate()`, `at()`, `bwidth()`, `nograph` như Stata; `dsge` báo
    "gaps not allowed" khi mẫu có khoảng trống như Stata (trước đây vẫn ước lượng); bảng kết quả của `merge` với
    `nogenerate`; `ereturn list` cắt macro dài như Stata; `matrix list` với tên cột có ngoặc.
  - Do-file minh họa `KTL_bayes_dsge`.
- Đợt lab DSGE Ch.15-19 (29/11/2026): `bayes` nhiều chuỗi (`nchains()`, `init#()`, `initall()`), `bayesstats grubin`,
  `bayesstats summary, sepchains`; `irf` ghi tệp .irf đọc lại được bằng `use`; `estimates table` theo `est_table.ado`;
  lệnh mới `checksum`, `tsappend`, `timer`, `twoway scatteri`; `import delimited`, `save`, `merge`, `collapse` lưu kiểu
  và định dạng biến như Stata; lệnh vọng lại và `display` ngắt dòng theo `set linesize`.
- Đợt thực nghiệm lựa chọn rời rạc (DCE, 1/12/2026): thiết kế phiếu `genfact`, `dcreate`, `blockdes`, `evaldes`;
  `clogit` (theo `clogit.ado`), `cmset`, `cmclogit`/`asclogit`; `wtp` (delta, Fieller, Krinsky-Robb); `mixlogit`,
  `mixlcov`, `mixlbeta`, `mixlpred` (dãy Halton như `mixlogit.ado`); `lclogit2`, `lclogitml2`, `lclogitpr2`,
  `lclogitcov2`, `lclogitwtp2`. Do-file minh họa `DCE_thuc_hanh` với dữ liệu `traindata.dta`.
- Đợt bộ sinh số ngẫu nhiên (2/12/2026): mọi lần rút số dùng chung một dòng mt64 như Stata (`py/stata/srng.py`).
  Sau cùng một `set seed`, `runiform()`, `runiformint()`, `rexponential()`, `rlogistic()`, `rweibull()`, `rcauchy()`,
  `rlaplace()`, `rbinomial()` (khi n·min(p, 1-p) không quá 15), `rnbinomial()`, hàm Mata `runiform()`, cùng các lần rút
  của `bootstrap`, `bsample`, `sample`, `splitsample` khớp Stata 19 từng bit. `rnormal()`, `rgamma()`, `rpoisson()`,
  `rt()`, `rchi2()`, `rbeta()` lấy số từ mt64 bằng phép nghịch đảo hàm phân phối nên đúng phân phối, tái lập được
  với `set seed`, nhưng khác số của Stata (Stata dùng thuật toán riêng chưa công bố).
- Sửa `synth`/`synth2` (2/12/2026): trên trang và trên máy nay dùng chung một bộ giải trọng số W (tập tích cực chính xác,
  thêm ridge rất nhỏ để nghiệm duy nhất), nên hai nơi cho cùng kết quả; trước đây trang dùng bộ giải khác nên trọng số
  lệch bản máy (California: Montana 0,213 so với 0,202). Phép dò V bằng Nelder-Mead dừng khi lâu không còn cải thiện
  thay vì chạy tới trần vòng lặp: do-file `scm_california` trên trình duyệt từ khoảng 6 phút còn khoảng 1,5 phút.
  Đối chiếu Stata MP 19: `synth` với V cố định (Đà Nẵng) khớp trọng số và RMSPE tới chữ số hiển thị; `synth2, nested allopt`
  (California) RMSE 1,7553 so với 1,7552, trọng số lệch không quá 0,003.
- Nguồn dữ liệu mẫu bổ sung: `evaluation.dta` (HISP, Gertler và cộng sự, *Impact Evaluation in Practice*, World Bank);
  `card.csv` (Card 1995) và `kielmc.csv` (Kiel và McClain 1995) qua bộ dữ liệu của Wooldridge;
  `senate.csv` (Cattaneo, Frandsen và Titiunik 2015); `luong.dta`, `luongmei.dta` là dữ liệu tổng hợp của sách;
  dữ liệu QLY802 là dữ liệu mô phỏng của học phần; các bộ dữ liệu Wooldridge lấy qua `bcuse` từ kho dữ liệu của sách
  *Introductory Econometrics*; `auto`, `lifeexp`, `nlswork` là dữ liệu mẫu của StataCorp. Tất cả chỉ dùng cho học tập.
- Đối chiếu với Stata MP 19: `bacondecomp`, `did_imputation`, `psacalc`, `rdrobust` (cả fuzzy), `rddensity`, `pstest`
  khớp tới chữ số hiển thị; `ddml` lệch nhẹ do chia fold ngẫu nhiên; `synth`/`synth_runner` lệch khoảng 0,004 do tối ưu V.

- Mở một thư mục trên máy (Chrome/Edge) để `use`, `save`, `graph export`, `esttab using`, `outreg2`, `log using` đọc/ghi trực tiếp.
- Trình duyệt khác: kéo thả file lên, tải kết quả về (từng file hoặc .zip).
- Dữ liệu không rời khỏi máy người dùng.

## Giới hạn
- Hỗ trợ khoảng 290 lệnh (gõ `help` trên trang để xem), không phải toàn bộ Stata; không chạy `sem`. `mata` chỉ có bản rút gọn:
  chưa có struct, class, con trỏ tổng quát, thư viện .mlib, `moptimize`.
- Chưa có phần lớn lệnh panel mở rộng (`xtabond`, `xtlogit`, `xtgls`...); chuỗi thời gian chưa có `svar`, `egarch`,
  `tarch`, `tssmooth hwinters`.
- `list` nhiều biến vượt độ rộng màn hình chưa chuyển sang dạng khối như Stata; `codebook` in khác bố cục Stata 19.
- Số ngẫu nhiên: bộ sinh mt64 trùng Stata, nhưng `rnormal()`, `rgamma()`, `rpoisson()`, `rt()`, `rchi2()`, `rbeta()` và
  `rbinomial()` với n·p lớn cho số khác Stata, nên mô phỏng có các hàm này (và mọi lần rút số sau chúng) chỉ gần Stata;
  `version` nhỏ hơn 14 (bộ sinh kiss32) chưa được hỗ trợ.
- Bayes (`bayes:`): chỉ có `dsge`, `dsgenl`, `regress`, chưa có Gibbs, `bayespredict`,
  `bayesirf`, `bayesstats ppvalues`, `bayestest model`; kết quả chỉ gần Stata trong sai số Monte Carlo (tỷ lệ chấp nhận
  và ESS cùng cỡ nhưng không trùng); `bayes: dsgenl` chậm trên trình duyệt vì phải tìm trạng thái dừng ở mỗi lần lặp.
- `teffects psmatch`: sai số chuẩn theo Abadie–Imbens (2006), chưa hiệu chỉnh cho propensity score ước lượng (AI 2016).
- `kmatch`: băng thông theo quy tắc pair-matching, sai số chuẩn coi trọng số là cố định.
- `ppmlhdfe`: chưa hỗ trợ `d()`/`predict`; `margins` chưa hỗ trợ sau poisson, nbreg, tobit, ologit, mlogit.
- `synth2`: tối ưu hóa V bằng Nelder–Mead (Stata dùng `ml` với nr/dfp/bfgs), nên với `nested` không có `allopt` hoặc
  khi nhiều tổ hợp V cho độ khớp gần như nhau, V và trọng số có thể lệch Stata vài phần trăm (California, `nested`:
  RMSE 1,7553 so với 1,7760 của Stata). Kiểm định placebo dùng một lần dò V rút gọn cho mỗi đơn vị; đơn vị có pre-MSPE
  sát ngưỡng `cut()` có thể được giữ hoặc loại khác Stata (California: bang số 8 có tỷ lệ 2,097 so với ngưỡng 2).

## Phát triển
- Engine: `py/stata/` (thông dịch do-file, quản lý dữ liệu, ước lượng, đồ thị). `py/rdpkg/`: phần tính toán của gói rdrobust/rddensity (GPL-3.0, Calonico, Cattaneo, Farrell, Titiunik; Cattaneo, Jansson, Ma).
- Chạy thử một do-file trên máy: `python3 tests/run_do.py examples/do/RDD_sample_dofile.do /tmp/work`
- Sau khi sửa engine: `python3 tools_build.py` để tạo lại `py.zip`.

## Nhãn hiệu

Stata® là nhãn hiệu đã đăng ký của StataCorp LLC. Trang này là dự án giảng dạy độc lập, không liên kết với StataCorp và không được StataCorp bảo trợ.

Stata® is a registered trademark of StataCorp LLC. This is an independent educational project, not affiliated with or endorsed by StataCorp.
