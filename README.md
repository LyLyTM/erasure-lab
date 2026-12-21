# erasure-lab

Phòng thí nghiệm số học chính xác cho **concept erasure như một bài toán
mẫu hữu hạn**: leakage đo trên chính pool đã fit eraser rơi xuống dưới
mức ngẫu nhiên (ảo giác in-sample), leakage held-out là một đường cong
theo cỡ mẫu fit, công thức plug-in dự đoán đường cong đó mà không cần
train probe, lợi ích debiasing đến trước erasure, trimming SAE không cải
thiện theo số nhãn trong khi dictionary dùng làm prior (chiếu bỏ span
của decoder atom) tiết kiệm nhãn, và linear guardedness có thể cùng tồn
tại với khả năng khôi phục phi tuyến gần hoàn hảo. Theo Arsalan Kaleem,
*Concept Erasure Is a Finite-Sample Problem: The In-Sample Illusion, and
Sparse Autoencoders as a Label-Efficient Prior*
([arXiv:2612.27328v1](https://arxiv.org/abs/2612.27328v1), nộp
16/12/2026).

Toàn bộ chỉ dùng thư viện chuẩn Python, số học `Fraction` chính xác.
Quần thể là tập atom hữu hạn (tọa độ hữu tỉ, thuộc tính `s` và nhãn task
`y` đều nhị phân); phân phối của hiệu trung bình lớp mẫu
`Delta_hat` được dựng bằng convolution số nguyên trên **toàn bộ** mẫu
fit cân bằng, nên leakage held-out kỳ vọng là đúng tuyệt đối, không
nhiễu Monte Carlo — trừ công thức plug-in (3) và analogue Monte Carlo
Gauss chiều lớn, cả hai đều ghi rõ là float.

## Phạm vi đọc bài báo

Đã đọc abstract và toàn văn HTML Mục 1–11 + Phụ lục A–B (giao thức
held-out/in-sample Mục 3, đẳng thức (2) Mục 4, plug-in (3) Mục 5,
debiasing Mục 6, trimming Mục 7, atom-span (4)/hybrid/controls/equal
retention cost/label-free ranking Mục 8, MLP probe Mục 9). Analogue tự
dựng có ghi rõ: probe leakage là LDA (bài báo dùng logistic `C=1`) hoặc
Bayes tối ưu; quần thể chính `d=2`, `x = s·(1,1/4) + y·(1/4,1) + eps`,
`eps` đều trên `{±1/2}^2` (16 atom, chưa edit thì tách được hoàn toàn
nên leakage gốc = 1); quần thể dictionary `d=4` với 8 decoder atom,
latent thuộc tính/task và một thành phần thuộc tính nằm ngoài span của
hai atom thuộc tính; xếp hạng atom dùng điểm `|Delta_hat·d_i|·E[z_i]`
(probe-direction analogue của `|w·d_i|·E[z_i]`); LEACE dùng covariance
tổng `Cov(X)` (oracle hoặc ước lượng từ mẫu kèm shrinkage); INLP chiếu
bỏ hướng LDA của biểu diễn dư hiện tại; thang mẫu bị nén mạnh so với
bài báo (n theo lớp thay vì tổng số mẫu hàng trăm–nghìn, `k=2` atom
thay vì 200) nên chỉ so sánh định tính và tỉ lệ, không so số tuyệt đối.

## Cài đặt và chạy

```bash
python3 -m unittest discover -s tests        # 29 test, ~7 giây
python3 benchmarks/bench_erasure.py           # 15 bảng, ~68 giây
```

Không cần cài đặt; import trực tiếp `erasure_lab.core`.

## Phát hiện chính (chính xác tuyệt đối trừ khi ghi khác)

- **Ảo giác in-sample tái lập đúng cơ chế (2).** Fit eraser trên pool
  của chính probe: leakage mean-difference/LEACE = 0,414 / 0,392 /
  0,404 tại nửa pool `m = 1/2/3` mẫu mỗi lớp — dưới mức ngẫu nhiên,
  khớp định tính 0,37–0,40 của bài báo — trong khi edit cố định không
  fit trên pool (chiếu bỏ trục x) cho 0,625 / 0,563 / 0,555. Đẳng thức
  `P·Delta_A = -P·Delta_B` đúng tuyệt đối từng cặp nửa pool. INLP một
  vòng cho ảo giác yếu hơn hẳn (0,590 / 0,633 / 0,645; bài báo INLP
  in-sample 0,72 so held-out 0,85), và INLP hai vòng ở `d=2` cạn hạng
  nên leakage ≈ 1/2 (0,492 tại `m=2`) — giới hạn analogue chiều thấp.
- **Leakage held-out là đường cong cỡ mẫu.** Kỳ vọng chính xác trên mọi
  mẫu fit: 0,668 → 0,607 → 0,563 → 0,539 → 0,523 tại
  `n = 1/2/4/8/16` mẫu mỗi lớp, không bao giờ chạm 1/2 ở các `n` liệt
  kê được; task accuracy đi kèm 0,832 → 0,977. Chiều không gian là
  động lực: quần thể atom chính xác `A=e1` cho leakage tại `n=1/2/4`
  là 0,625/0,555/0,519 ở `d=2`, 0,719/0,656/0,618 ở `d=3`,
  0,786/0,722/0,679 ở `d=4`. MC Gauss (float, `||Delta||=4,34`,
  leakage gốc ≈0,985): `d=512` cho 0,963 tại `n=50` và 0,713 tại
  `n=1508` (bài báo 0,94 → 0,63), `d=128` cho 0,899 → 0,613 — tức
  chiều hiệu dụng của biểu diễn thật nhỏ hơn chiều danh nghĩa 512;
  xấp xỉ góc `E||P·Delta||² ≈ ||Delta||²(d-1)(4/n)/(||Delta||²+4d/n)`
  khớp MC tới 3 chữ số (residual 1,124 so 1,124 tại `d=512, n=1508`).
- **LEACE và mean-difference cho leakage giống hệt nhau — và đó là một
  đẳng thức.** Mọi eraser dạng `P = I - Delta_hat·vᵀ/(v·Delta_hat)` đều
  có `range(Pᵀ) = Delta_hat^⊥`, nên không gian hàm điểm của probe LDA
  trùng nhau: leakage và task accuracy kỳ vọng của LEACE (oracle
  covariance, covariance mẫu, mọi shrinkage) bằng **tuyệt đối** của
  mean-difference tại mọi `n` thử, giải thích vì sao bài báo thấy hai
  phương pháp "behave identically" (0,369 so 0,370). Khác biệt duy nhất
  là distortion: LEACE thấp hơn (1,334 so 1,418 tại `n=1`; 1,360 so
  1,506 tại `n=8`) vì `v = Cov(X)⁻¹Delta_hat` tối thiểu hoá
  `E||Px-x||²`. Shrinkage covariance mẫu chỉ đổi distortion, không đổi
  leakage, và không đơn điệu: distortion 2,263 (shrink 0) → 2,629
  (0,01, mức bài báo dùng) → 1,908 (0,1) → 1,444 (1,0, trùng tuyệt đối
  mean-difference) tại `n=2`.
- **Plug-in (3) dự đoán đúng dạng đường cong nhưng cao hơn leakage
  thật, và phần chênh tách được.** Tại `n=2`/lớp: plug-in 0,650 so
  leakage LDA quần thể chính xác 0,607; probe hữu hạn còn thấp hơn nữa
  (0,564 / 0,579 / 0,591 tại probe `m=1/2/4` mỗi lớp, tiến về 0,607).
  Bài báo ghi plug-in cao hơn đo thật tối đa 0,11 ở `n` nhỏ vì Bayes
  rule là cận trên cho probe train trên mẫu hữu hạn — analogue cho
  thấy cả hai tầng chênh (Gauss/atom và probe hữu hạn) cùng chiều.
- **Debiasing đến trước erasure.** Classifier task train ở `rho=1`
  (`s=y`): OOD balanced accuracy 0,783 → 0,871 → 0,931 → 0,960 →
  0,977 tại `n=1/2/4/8/16`, tức tại `n=4` đã lấy 73% tổng lợi ích OOD
  trong khi leakage vẫn 0,563; bản swapped (`s=-y`) đi 0,695 → 0,996.
  Chưa edit, OOD balanced sụp 1,000 → 0,875 → 0,750 khi
  `rho = 1/2 → 0,96 → 1`. Hai tuyên bố "classifier hết bias" và
  "thuộc tính đã bị xoá" tách nhau rõ như Mục 6 của bài báo.
- **Trimming phẳng theo `n`, span thắng ở `n` nhỏ, hybrid thắng
  leakage nhưng trả giá task trong analogue.** Quần thể dictionary
  (leakage gốc 0,969, task 0,922): trimming xếp hạng bằng nhãn cho
  leakage 0,799 (`n=1`/lớp) → 0,778 (`n=2`), oracle 0,750 — gần như
  không học thêm từ nhãn. Atom-span `k=2`: 0,762 → 0,748, thắng LEACE
  tại `n=1` (0,795) nhưng thua tại `n=2` (0,736) — điểm cắt analogue
  của mốc 100–250 mẫu trong bài báo, thang bị nén. Hybrid
  span+LEACE leakage tốt nhất mọi `n` thử (0,642 / 0,602) nhưng task
  chỉ 0,655 / 0,646 so span 0,779 / 0,813, vì trong analogue thành
  phần thuộc tính dư nằm đúng tọa độ task — khác bài báo, nơi hybrid
  giữ được retention; đây là cảnh báo equal-cost chứ không phải phản
  bác. Encoder-span là control tệ đúng nghĩa: leakage 0,902 / 0,929,
  task 0,551 / 0,521. Xác suất chọn đúng hai atom thuộc tính tăng
  0,650 → 0,760 từ `n=1` lên `n=2`: nhãn chỉ phải xếp hạng, không
  phải ước lượng hướng.
- **Label-free ranking phụ thuộc salience tuyệt đối.** Khi thuộc tính
  nổi trong dictionary (`E[z]` lớn), xếp hạng không nhãn chọn span
  leakage 0,750 (task 0,688) — ngang span có nhãn oracle; khi thuộc
  tính lặng (`E[z]` nhỏ), span không nhãn leakage 1,000, task 0,500
  (chọn đúng span task), và ngay cả span có nhãn cũng chỉ đạt 0,856
  tại `n=2`. Khớp tương phản Bias in Bios (không nhãn 0,737) so
  synthetic (không nhãn ≥0,99) của bài báo.
- **Frontier chi phí retention và chọn `k`.** Span `k=1` và `k=2` cho
  cùng leakage/task (0,750/0,875) nhưng variance bị xoá 0,325 so
  0,450 — atom thứ hai tốn variance mà không mua thêm erasure;
  `k=3`: 0,688/0,688, variance xoá 0,800; `k=4`: leakage 0,500 nhưng
  task 0,500, variance xoá 1,000. INLP một vòng đạt 0,625/0,875 với
  variance xoá 0,412, LEACE oracle 0,500/0,875 với 0,473 — ở analogue
  này INLP/LEACE oracle nằm trên frontier tốt hơn span tại cùng task,
  ngược thứ hạng `n` nhỏ, đúng vì span chỉ thắng khi nhãn khan hiếm.
  Per-token trimming thỏa đẳng thức (1) tuyệt đối qua `zbar`, còn
  pooled trimming khác hẳn trên ví dụ token đối nghịch.
- **Linear guardedness không phải removal.** Quần thể XOR
  `x=(s/2, u, s·u)`: sau LEACE oracle, probe LDA = 1/2 tuyệt đối nhưng
  Bayes probe = 1 tuyệt đối. Quần thể radius (hai lớp cùng trung bình,
  `Delta=0`): eraser là identity, LDA = 1/2 ngay cả chưa edit, Bayes
  = 1. Tương phản MLP 0,97 so linear 0,54 của bài báo ở dạng cực trị
  chính xác.
- **Separation dư giải thích leakage nhưng atom rời rạc làm nó thô.**
  Tỉ số Mahalanobis separation² còn lại so leakage trên 11 edit có
  Spearman 0,969 (bài báo 0,97–0,99); span `k=2` còn đúng 1/8
  separation² nhưng leakage vẫn 0,750 vì atom rời rạc tạo cao nguyên
  độ chính xác — separation liên tục, leakage trên atom thì bậc thang.

## English summary

Exact finite-population analogue of Kaleem (arXiv:2612.27328v1) on
concept erasure as a finite-sample problem. Rational atom populations,
exact projectors (mean-difference, LEACE, INLP, SAE trimming, decoder
atom-span, hybrid), and complete enumeration of balanced fitting
samples via integer convolution, so expected held-out leakage is an
exact `Fraction` (plug-in Eq. (3) and large-dimension Gaussian Monte
Carlo are float). Findings: in-sample leakage falls below chance
(0.392 at half-pool size 2/class) via the exact identity
`P·Delta_A = -P·Delta_B`, while a fixed edit stays above chance and
INLP's illusion is weaker; held-out leakage is a sample-size curve
(0.668 → 0.523 for n = 1 → 16/class) driven by dimension; LEACE and
mean-difference leakage are *exactly* identical for LDA probes
(`range(Pᵀ) = Delta_hat^⊥` for both), differing only in distortion,
and covariance shrinkage moves distortion non-monotonically without
touching leakage; the plug-in formula overestimates exact leakage
(0.650 vs 0.607) and finite probes sit lower still; OOD debiasing
arrives before erasure; trimming is flat in n, atom-span wins at tiny
n, the hybrid wins leakage at a task cost in this analogue, encoder
spans fail as controls, and label-free ranking works only when the
attribute is salient; XOR/radius populations give linear leakage
exactly 1/2 with Bayes leakage exactly 1.

## Cấu trúc

- `erasure_lab/core.py` — đại số tuyến tính hữu tỉ chính xác, projector
  eraser, quần thể atom, probe LDA/Bayes/optimal-linear, phân phối
  `Delta_hat` bằng convolution nguyên (có phân rã tọa độ độc lập),
  giao thức in-sample bằng số nguyên chính xác, edit dictionary,
  OOD debiasing, MC Gauss.
- `tests/test_erasure.py` — 29 test.
- `benchmarks/bench_erasure.py` — 15 bảng số liệu.
