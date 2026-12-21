# qrankmetric-lab

Mô phỏng chính xác quy mô nhỏ **mã lượng tử rank-metric** — chặn
Singleton, check space MRD cộng tính, construction Gabidulin tự trực
giao và sector CSS — theo Ryutaroh Matsumoto và Ferruh Özbudak,
*Singleton Bounds and Optimal Stabilizer Constructions for Quantum
Rank-Metric Codes* ([arXiv:2612.30645](https://arxiv.org/abs/2612.30645),
nộp 18/12/2026). Đã đọc abstract + toàn văn HTML Mục 1–6: lỗi Pauli
trên `n` lớp × `m` qudit chiều `q` được gắn nhãn ma trận `n × 2m`
trên `F_q` (nửa trái X, nửa phải Z), trọng số là hạng trên `F_q`;
khoảng cách `d ≥ 1` tại `K > 1` khả thi iff `max(n,2m)(d−1) < mn`,
`K` lớn nhất là `q^(mn − max(n,2m)(d−1))` (Định lý 3.3/6.1); mã
stabilizer đạt chặn iff check space là MRD cộng tính (Định lý 3.11);
construction tối ưu bằng Gabidulin tự trực giao Hermitian (`n ≤ 2m`)
hoặc symplectic (`n ≥ 2m`) với khai triển scaled-trace chung
(Định lý 4.2, 5.2, 5.5); chặn CSS cộng tính
`log_q K ≤ mn − max(m,n)(d_X + d_Z − 2)` với đẳng thức iff mỗi sector
check khác không là MRD (Hệ quả 3.8, Định lý 3.12); chặn mixed/column
của Kim và cộng sự đạt được iff `d` lẻ và `n ≥ 2m`, hoặc `d = 2` và
`n ≤ 2m` (Hệ quả 6.3).

Lab cài lại độc lập bằng thư viện chuẩn thuần, **số học trường hữu hạn
chính xác toàn bộ** (GF(p^e) tự cài, bảng nhân, Frobenius, trace):
cơ sở scaled-trace trực chuẩn dựng bằng Gram–Schmidt quay lui cho dạng
`Tr(γxy)` (Lemma 4.1 — cơ sở đa thức thường *không* dùng được, và
biến đổi cột đơn thuần cũng không làm Gabidulin thường thành isotropic
ở `(4,2)`/`(6,2)`: 0/20160 phép biến đổi), tìm điểm đánh giá thỏa điều
kiện tự trực giao Hermitian/symplectic chính xác, khai triển
`Ψ^row`/`Ψ^col` nguyên văn, census vét cạn không gian con isotropic
và sector MRD bằng bitmask, census MRD cộng tính trong `M_2(F_4)`.
Construction tổng quát cài cho `q` nguyên tố; `q = 4` xuất hiện ở
census cộng tính và ví dụ CSS phi tuyến thu nhỏ.

## Phát hiện chính (số chính xác, quy mô nhỏ)

- **Construction của bài chạy thật ở mọi miền**: `(3,2,2)`, `(4,2,2)`,
  `(3,3,2)`, `(5,2,2)`, `(4,3,2)` kiểm chứng brute-force toàn bộ
  `C^⊥` (isotropic, `log_q K` chạm chặn, khoảng cách đúng `d`,
  `minrank C = min(n,2m)−d+2`, MRD, **không tách CSS** kể cả khi
  `n ≤ m` như `(3,3)`); `(5,3,3)`, `(6,3,3)` (Example 2.4:
  `[[18,6]]`, `d=3`), `(7,3,3)`, `(9,4,4)` kiểm chứng ở mức cơ sở +
  chứng chỉ; `q=3` cũng đạt ở `(3,2,2)`, `(4,2,2)`, `(5,2,2)`.
  Phân bố hạng `C^⊥` thuần (không hạng 1) và số ma trận hạng `d`
  khớp Hệ quả 3.4 từng số: 105 tại `(3,2)`, 525 tại `(4,2)`,
  441 tại `(3,3)`.
- **Check tối ưu rất hiếm và có cấu trúc**: lấy mẫu 2000 không gian
  con isotropic 4 chiều ngẫu nhiên ở `(3,2)` cho `minrank C` là 1
  (610 ca) hoặc 2 (1390 ca), **0 ca MRD** (cần ≥ 3). Census điểm đánh
  giá: 720/2520 bộ `P` độc lập có thứ tự thỏa điều kiện Hermitian ở
  `(3,2)`, cho đúng **48 check space tối ưu phân biệt**; 2160/20160
  cơ sở `g` có `μ_1(g)=0` ở `(4,2)`, cho 144 check space `G_1` phân
  biệt.
- **Biên không khả thi xác nhận bằng census toàn bộ**: `(3,1)` có
  1/63/315/135 không gian isotropic theo chiều 0–3 và `(2,2)` có
  1/255/5355/11475/2295, mọi ca `K > 1` đều khoảng cách đúng 1 —
  khớp điều kiện `max(n,2m)(d−1) < mn` sắc.
- **Sector CSS tối ưu đếm được**: trong 788035 không gian con 3 chiều
  của `M_3(F_2)` chỉ **192 sector MRD**; mỗi sector MRD có đúng
  **2 đối tác MRD trực giao trace**, tổng 384 cặp có thứ tự — toàn bộ
  cặp sector CSS tối ưu `(3,3,d_X=d_Z=2)`. Cặp bất đối xứng cũng đạt
  chặn, ví dụ `(4,4,d_X=3,d_Z=2)` cho `log_2 K = 4` với
  `|C_X|=16`, `|C_Z|=256`, minrank sector 4 và 3 (chỉ số chéo đúng
  như Định lý 3.12). Khe CSS–tối ưu: 0 khi `n ≤ m`, `2(n−m)(d−1)` khi
  `m < n ≤ 2m`, `n(d−1)` khi `n > 2m` — tại `(7,3,2)` là 14 so 7.
- **MRD cộng tính phần lớn phi tuyến**: census toàn bộ 200787 không
  gian con `F_2` 4 chiều của `M_2(F_4)` cho **672 mã MRD cộng tính
  kích thước 16, chỉ 72 mã `F_4`-tuyến tính, 600 mã (89%) không
  `F_4`-tuyến tính**. Một mã phi tuyến như vậy làm sector `C_Z` cho
  CSS `q=4, n=m=2, (d_X,d_Z)=(2,1)` đạt đẳng thức chặn CSS
  (`log_4 K = 2`) — bản thu nhỏ của hiện tượng Example 3.13 (`q=9`,
  chưa tái lập nguyên văn ở đây).
- **Chặn cũ lỏng đúng chỗ bài chỉ ra**: `(16,4,4)` row/whole-cell/
  mixed cho 40/32/28 so tối ưu 16; `(9,4,4)` cho 12/18/14 so 9;
  trên lưới `n≤14, m≤8, d≤7` với `k>0` (224 ô), mixed bound bằng tối
  ưu ở đúng 89 ô, tất cả thuộc hai trường hợp Hệ quả 3.6(3), 0 ô
  ngoài. `d` lớn nhất theo `K` không phải lũy thừa của `q` cũng khớp
  dạng nguyên chính xác, ví dụ `(3,2)`: `K=3` còn `d=2`, `K=5` tụt
  xuống `d=1` (Example 3.5).

Giới hạn trung thực: construction tổng quát chỉ cài `q` nguyên tố
(bài cho mọi lũy thừa nguyên tố, gồm bản twisted Gabidulin); điểm
đánh giá tự trực giao tìm bằng tìm kiếm ngẫu nhiên có seed kiểm điều
kiện chính xác, không cài chứng minh tồn tại của Định lý 5.1/5.4;
ca lớn kiểm chứng bằng cơ sở + MRD + chứng nhân hạng `d` (khoảng
cách suy từ Định lý 3.11) thay vì liệt kê `C^⊥`; Example 3.9
(`q=4, K=32`) và 3.13 (`q=9` sector phi tuyến) chưa tái lập nguyên
văn, chỉ có bản thu nhỏ `q=4` ở trên.

## Chạy

```bash
python3 -m unittest discover -s tests -v      # 19 test
python3 benchmarks/bench_qrankmetric.py       # 15 bảng chính xác
```

Thư viện chuẩn thuần, Python ≥ 3.10, không phụ thuộc ngoài.

## English summary

Exact small-case laboratory for quantum rank-metric codes
(arXiv:2612.30645): the Singleton bound `log_q K ≤ mn − max(n,2m)(d−1)`,
stabilizer optimality iff the check space is additive MRD, Hermitian/
symplectic self-orthogonal Gabidulin constructions with scaled-trace
expansions (verified by full dual enumeration at small sizes and by
basis certificates up to `(9,4,4)`), CSS sector bounds with asymmetric
distances, and exhaustive censuses: infeasible-boundary isotropic
subspaces, 192 MRD sectors in `M_3(F_2)` with exactly 2 orthogonal MRD
partners each, and 672 additive MRD codes in `M_2(F_4)` of which only
72 are `F_4`-linear. Pure standard library, exact finite-field
arithmetic throughout.
