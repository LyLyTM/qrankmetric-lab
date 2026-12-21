"""15 exact benchmark tables for qrankmetric-lab.

All arithmetic is exact finite-field integer arithmetic.
Run: python3 benchmarks/bench_qrankmetric.py
"""
import itertools
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qrankmetric_lab.core import *


def table(n, title):
    print(f"\n== Bang {n}: {title} ==")


def main():
    t0 = time.time()

    table(1, "Layout trong bai: row/whole-cell/mixed/CSS so toi uu (4)")
    print("(n,m,d)  row whole mixed CSS(d,d) optimal_k")
    for n, m, d in [(16, 4, 4), (9, 4, 4), (7, 3, 2), (4, 3, 2),
                    (3, 2, 2), (6, 3, 3)]:
        print((n, m, d), row_bound(n, m, d), whole_cell_bound(n, m, d),
              mixed_bound(n, m, d), css_max_log_q_K(n, m, d, d),
              max_log_q_K(n, m, d))

    table(2, "Kha thi d>=2 (K>1) theo (n,m): d lon nhat")
    print("n\\m", list(range(1, 9)))
    for n in range(1, 13):
        row = []
        for m in range(1, 9):
            d = 1
            while feasible_K_gt_1(n, m, d + 1):
                d += 1
            row.append(d)
        print(n, row)

    table(3, "d lon nhat theo K (cong thuc nguyen chinh xac)")
    for n, m in [(3, 2), (6, 3)]:
        print(f"(n,m)=({n},{m}) K=2..{2 ** (m * n)}:",
              [(K, largest_d_for_K(n, m, K, 2))
               for K in range(2, 2 ** (m * n) + 1)
               if K == 2 or largest_d_for_K(n, m, K, 2)
               != largest_d_for_K(n, m, K - 1, 2)])

    table(4, "Mixed bound (6) bang toi uu khi nao (luoi n<=14,m<=8,d<=7)")
    total = equal = 0
    by_case = {"d le,n>=2m": 0, "d=2,n<=2m": 0, "khac": 0}
    for n in range(2, 15):
        for m in range(1, 9):
            for d in range(2, 8):
                if max_log_q_K(n, m, d) < 1:
                    continue
                total += 1
                if mixed_bound(n, m, d) == max_log_q_K(n, m, d):
                    equal += 1
                    if d % 2 == 1 and n >= 2 * m:
                        by_case["d le,n>=2m"] += 1
                    elif d == 2 and n <= 2 * m:
                        by_case["d=2,n<=2m"] += 1
                    else:
                        by_case["khac"] += 1
    print("o luoi k>0:", total, "mixed=optimal:", equal, by_case)

    table(5, "Construction toi uu nho, kiem chung brute-force dual day du")
    print("(n,m,d) regime trials |C| minrankC logK bound dist iso split")
    for n, m, d in [(3, 2, 2), (4, 2, 2), (3, 3, 2), (5, 2, 2), (4, 3, 2)]:
        field, mats, info = construct_optimal_check(n, m, d, seed=1)
        log_k, dist, iso = stabilizer_parameters(field, mats, n, m)
        print((n, m, d), info["regime"], info["trials"], len(mats),
              min_rank_nonzero(field, mats), log_k, max_log_q_K(n, m, d),
              dist, iso, is_split_css(field, mats, n, m))

    table(6, "Construction lon hon (basis + chung chi, khong liet ke C^perp)")
    print("(n,m,d) regime trials dimC logK bound iso split")
    for n, m, d in [(5, 3, 3), (6, 3, 3), (7, 3, 3), (9, 4, 4)]:
        field, basis, info = construct_optimal_basis(n, m, d, seed=1)
        dim = len(rref_basis(field, [flatten(A) for A in basis]))
        iso = all(symplectic_pairing(field, A, B, m) == 0
                  for A in basis for B in basis)
        print((n, m, d), info["regime"], info["trials"], dim,
              m * n - dim, max_log_q_K(n, m, d), iso,
              is_split_css_basis(field, basis, n, m))

    table(7, "Construction q=3")
    for n, m, d in [(3, 2, 2), (4, 2, 2), (5, 2, 2)]:
        field, mats, info = construct_optimal_check(n, m, d, q=3, seed=1)
        cert = stabilizer_certificate(field, mats, n, m, seed=2)
        print((n, m, d), info["regime"], "trials", info["trials"],
              "|C|", len(mats), cert)

    table(8, "Census isotropic bien khong kha thi (3,1) va (2,2), q=2")
    for n, m in [(3, 1), (2, 2)]:
        res = census_isotropic_f2(n, m)
        for k in sorted(res):
            print((n, m), "dimC", k, "subspaces", res[k]["subspaces"],
                  "isotropic", res[k]["isotropic"], "(K,d):count",
                  res[k]["dist"])

    table(9, "Census sector MRD va cap CSS toi uu 3x3")
    print("sector 2x3 dim3:", census_sector_mrd_f2(2, 3, 3))
    print("sector 3x3 dim3:", census_sector_mrd_f2(3, 3, 3))
    print("cap MRD truc giao 3x3:", css_mrd_pair_census_f2(3, 3, 3))

    table(10, "Cap sector CSS toi uu (dX,dZ) bat doi xung")
    print("(n,m,dX,dZ) trials |CX| |CZ| minrankCX minrankCZ (logK,dX,dZ) bound")
    for n, m, dx, dz in [(3, 3, 2, 2), (3, 4, 2, 2), (4, 3, 2, 2),
                         (5, 3, 2, 2), (4, 4, 3, 2), (4, 4, 2, 3)]:
        field, cx, cz, trials = css_pair_search(n, m, dx, dz, seed=1)
        print((n, m, dx, dz), trials, len(cx), len(cz),
              min_rank_nonzero(field, cx), min_rank_nonzero(field, cz),
              css_parameters(field, cx, cz, n, m),
              css_max_log_q_K(n, m, dx, dz))

    table(11, "Khe CSS so toi uu tong quat (8)")
    print("(n,m,d) optimal_k css_k gap")
    for n, m, d in [(3, 3, 2), (3, 4, 2), (4, 3, 2), (7, 3, 2),
                    (5, 3, 3), (9, 4, 4)]:
        print((n, m, d), max_log_q_K(n, m, d), css_max_log_q_K(n, m, d, d),
              css_gap(n, m, d))

    table(12, "MRD cong tinh M2(F4): tuyen tinh F4 so phi tuyen + CSS phi tuyen")
    res = census_additive_mrd_m2_f4()
    print({k: v for k, v in res.items() if k != "example_nonlinear"})
    field4 = GF(2, 2)
    cz = res["example_nonlinear"]
    print("CSS q=4 (2,2) dX=2 dZ=1, CZ phi tuyen:",
          additive_css_parameters(field4, [((0, 0), (0, 0))], cz, 2, 2),
          "bound log4K", css_max_log_q_K(2, 2, 2, 1),
          "CZ F4-linear?", is_fq_linear(field4, [flatten(A) for A in cz]))

    table(13, "Census diem danh gia Gabidulin tu truc giao")
    big = GF(2, 4)
    beta, gamma = find_scaled_trace_subfield_basis_v2(big, 2, 2, seed=1)
    theta = find_normal_theta(big, 2, 2)
    tot = good = 0
    codes = set()
    for P in itertools.permutations(range(1, 16), 3):
        if not independent_over_prime(big, list(P)):
            continue
        tot += 1
        if hermitian_conditions(big, 2, 2, list(P), 1)[0][0] != 0:
            continue
        good += 1
        mats = [psi_row(big, 2, c, 3, 2, beta, gamma, theta)
                for c in gabidulin_eval(big, 2, list(P), 1)]
        codes.add(rref_basis(GF(2, 1), [flatten(A) for A in mats]))
    print("(3,2) P doc lap co thu tu:", tot, "Hermitian:", good,
          "check space toi uu phan biet:", len(codes))
    beta4, gamma4 = find_scaled_trace_basis_v2(big, 2, 4, seed=1)
    tot = good = 0
    codes = set()
    for g in itertools.permutations(range(1, 16), 4):
        if not independent_over_prime(big, list(g)):
            continue
        tot += 1
        if symplectic_moments(big, 2, list(g), 2)[1] != 0:
            continue
        good += 1
        mats = [psi_col(big, 2, u, 4, 2, beta4, gamma4)
                for u in gabidulin_eval(big, 2, list(g), 1)]
        codes.add(rref_basis(GF(2, 1), [flatten(A) for A in mats]))
    print("(4,2) co so g co thu tu:", tot, "mu1=0:", good,
          "check space G1 phan biet:", len(codes))

    table(14, "Check isotropic ngau nhien dim4 o (3,2): MRD hiem the nao")
    rng = random.Random(0)

    def pairing(u, v):
        s = 0
        for i in range(3):
            for j in range(2):
                s ^= ((u >> (i * 4 + j)) & 1) & ((v >> (i * 4 + 2 + j)) & 1)
                s ^= ((u >> (i * 4 + 2 + j)) & 1) & ((v >> (i * 4 + j)) & 1)
        return s

    field = GF(2, 1)
    ranks = [mat_rank(field, unflatten(
        tuple((v >> i) & 1 for i in range(12)), 3, 4)) for v in range(4096)]
    trials = 2000
    dist = {}
    for _ in range(trials):
        basis = []
        while len(basis) < 4:
            v = rng.randrange(1, 4096)
            if all(pairing(v, b) == 0 for b in basis) \
                    and v not in span_f2(basis):
                basis.append(v)
        minr = min(ranks[v] for v in span_f2(basis) if v)
        dist[minr] = dist.get(minr, 0) + 1
    print("trials", trials, "minrank C distribution", dist,
          "(MRD can minrank>=3)")

    table(15, "Phan bo hang C^perp ma toi uu + cong thuc He qua 3.4")
    for n, m, d in [(3, 2, 2), (4, 2, 2), (3, 3, 2)]:
        field, mats, _ = construct_optimal_check(n, m, d, seed=1)
        basis = rref_basis(field, [flatten(A) for A in mats])
        pairing_vec = lambda u, v: symplectic_pairing(
            field, unflatten(u, n, 2 * m), unflatten(v, n, 2 * m), m)
        dual = dual_basis(field, basis, 2 * m * n, pairing_vec)
        dual_mats = [unflatten(v, n, 2 * m) for v in span(field, dual)]
        print((n, m, d), "|C^perp|", len(dual_mats),
              "rank dist", rank_distribution(field, dual_mats),
              "rank-d formula", rank_d_count_formula(
                  min(n, 2 * m), d, 2, max(n, 2 * m)),
              "minrank C", min_rank_nonzero(field, mats))

    print(f"\nTong thoi gian: {time.time() - t0:.1f} giay")


if __name__ == "__main__":
    main()
