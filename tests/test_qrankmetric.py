import itertools
import unittest

from qrankmetric_lab.core import *


class TestBounds(unittest.TestCase):
    def test_paper_layouts(self):
        # (16,4,4): row/whole-cell/mixed = 40/32/28, optimum k=16
        self.assertEqual(
            (row_bound(16, 4, 4), whole_cell_bound(16, 4, 4),
             mixed_bound(16, 4, 4), max_log_q_K(16, 4, 4)), (40, 32, 28, 16))
        # (9,4,4): 12/18/14, optimum 9
        self.assertEqual(
            (row_bound(9, 4, 4), whole_cell_bound(9, 4, 4),
             mixed_bound(9, 4, 4), max_log_q_K(9, 4, 4)), (12, 18, 14, 9))
        # (7,3,2): row=mixed=15, CSS bound 7, optimum 14
        self.assertEqual((row_bound(7, 3, 2), mixed_bound(7, 3, 2),
                          css_max_log_q_K(7, 3, 2, 2), max_log_q_K(7, 3, 2)),
                         (15, 15, 7, 14))
        # (4,3,2): optimum 6, CSS 4
        self.assertEqual((max_log_q_K(4, 3, 2), css_max_log_q_K(4, 3, 2, 2)),
                         (6, 4))

    def test_feasibility(self):
        self.assertFalse(feasible_K_gt_1(3, 1, 2))
        self.assertFalse(feasible_K_gt_1(2, 2, 2))
        self.assertTrue(feasible_K_gt_1(3, 2, 2))
        self.assertTrue(feasible_K_gt_1(6, 3, 3))
        for n in range(1, 13):
            for m in range(1, 9):
                for d in range(1, 8):
                    self.assertEqual(
                        feasible_K_gt_1(n, m, d),
                        2 * (d - 1) < min(n, 2 * m) or d == 1 and False
                        if d > 1 else max(n, 2 * m) * 0 < m * n)

    def test_largest_d(self):
        for n, m in [(3, 2), (4, 3), (6, 3), (7, 3)]:
            for log_k in range(0, m * n + 1):
                d = largest_d_for_log_q_K(n, m, log_k)
                self.assertGreaterEqual(max_log_q_K(n, m, d), log_k)
                self.assertLess(max_log_q_K(n, m, d + 1), log_k)
        # non-power-of-q K: exact integer form
        self.assertEqual(largest_d_for_K(3, 2, 3, 2), 2)   # Example 3.5 K=3
        self.assertEqual(largest_d_for_K(3, 2, 5, 2), 1)
        self.assertEqual(largest_d_for_K(6, 3, 64, 2), 3)

    def test_mixed_equality_conditions(self):
        # Corollary 3.6(3) on a grid where the optimum is positive
        for n in range(2, 15):
            for m in range(1, 9):
                for d in range(2, 8):
                    if max_log_q_K(n, m, d) < 1:
                        continue
                    equal = mixed_bound(n, m, d) == max_log_q_K(n, m, d)
                    expected = (d % 2 == 1 and n >= 2 * m) or (d == 2 and n <= 2 * m)
                    self.assertEqual(equal, expected, (n, m, d))

    def test_css_gap_formula(self):
        for n in range(1, 13):
            for m in range(1, 9):
                for d in range(2, 7):
                    gap = max_log_q_K(n, m, d) - css_max_log_q_K(n, m, d, d)
                    self.assertEqual(gap, css_gap(n, m, d))
                    if n <= m:
                        self.assertEqual(gap, 0)
                    elif n <= 2 * m:
                        self.assertEqual(gap, 2 * (n - m) * (d - 1))
                    else:
                        self.assertEqual(gap, n * (d - 1))


class TestFieldsAndGabidulin(unittest.TestCase):
    def test_gf_arithmetic(self):
        for p, e in [(2, 4), (2, 6), (3, 3), (2, 2)]:
            f = GF(p, e)
            for a in range(f.q):
                if a:
                    self.assertEqual(f.mul(a, f.inv(a)), 1)
                self.assertEqual(f.frobenius(a, e), a)
            # trace lands in prime field
            for a in range(f.q):
                self.assertTrue(all(d == 0 for d in f.digits(f.trace_to_prime(a))[1:]))

    def test_gabidulin_mrd(self):
        for rows, cols, k in [(3, 4, 1), (4, 4, 1), (3, 6, 1), (5, 6, 2),
                              (6, 4, 1), (3, 3, 2)]:
            field, mats = gabidulin_code(2, rows, cols, k)
            self.assertEqual(len(mats), 2 ** (max(rows, cols) * k))
            self.assertEqual(min_rank_nonzero(field, mats),
                             min(rows, cols) - k + 1)
            self.assertTrue(is_mrd(field, mats, rows, cols))

    def test_scaled_trace_basis(self):
        for deg in range(1, 9):
            big = GF(2, deg)
            beta, gamma = find_scaled_trace_basis_v2(big, 2, deg)
            self.assertTrue(independent_over_prime(big, beta))
            for i in range(deg):
                for j in range(deg):
                    self.assertEqual(
                        trace_sub_to_prime(big, 2, deg,
                                           big.mul(big.mul(gamma, beta[i]), beta[j])),
                        1 if i == j else 0)
        big = GF(3, 3)
        beta, gamma = find_scaled_trace_basis_v2(big, 3, 3, seed=1)
        for i in range(3):
            for j in range(3):
                self.assertEqual(
                    trace_sub_to_prime(big, 3, 3,
                                       big.mul(big.mul(gamma, beta[i]), beta[j])),
                    1 if i == j else 0)


class TestOptimalConstructions(unittest.TestCase):
    def check_optimal(self, n, m, d, q=2):
        field, mats, info = construct_optimal_check(n, m, d, q=q, seed=1)
        log_k, dist, iso = stabilizer_parameters(field, mats, n, m)
        self.assertTrue(iso)
        self.assertEqual(log_k, max_log_q_K(n, m, d))
        self.assertEqual(dist, d)
        self.assertEqual(min_rank_nonzero(field, mats),
                         check_mrd_min_rank(n, m, d))
        self.assertTrue(is_mrd(field, mats, n, 2 * m))
        self.assertFalse(is_split_css(field, mats, n, m))
        return field, mats

    def test_small_optimal(self):
        self.check_optimal(3, 2, 2)   # Example 3.5 parameters K=4, d=2
        self.check_optimal(4, 2, 2)
        self.check_optimal(3, 3, 2)   # n<=m yet non-split example
        self.check_optimal(5, 2, 2)
        self.check_optimal(4, 3, 2)

    def test_q3_optimal(self):
        self.check_optimal(3, 2, 2, q=3)

    def test_basis_constructions(self):
        for n, m, d in [(6, 3, 3), (7, 3, 3), (5, 3, 3)]:
            field, basis, info = construct_optimal_basis(n, m, d, seed=1)
            dim = len(rref_basis(field, [flatten(A) for A in basis]))
            self.assertEqual(dim, check_size_exp(n, m, d))
            self.assertTrue(all(symplectic_pairing(field, A, B, m) == 0
                                for A in basis for B in basis))
            self.assertFalse(is_split_css_basis(field, basis, n, m))
            self.assertEqual(m * n - dim, max_log_q_K(n, m, d))

    def test_rank_d_count(self):
        # Corollary 3.4: rank-d matrices in C^perp
        for n, m, d, expected in [(3, 2, 2, 105), (4, 2, 2, 525),
                                  (3, 3, 2, 441)]:
            field, mats, _ = construct_optimal_check(n, m, d, seed=1)
            basis = rref_basis(field, [flatten(A) for A in mats])
            pairing_vec = lambda u, v: symplectic_pairing(
                field, unflatten(u, n, 2 * m), unflatten(v, n, 2 * m), m)
            dual = dual_basis(field, basis, 2 * m * n, pairing_vec)
            dual_mats = [unflatten(v, n, 2 * m) for v in span(field, dual)]
            dist = rank_distribution(field, dual_mats)
            self.assertEqual(dist.get(d, 0), expected)
            self.assertEqual(expected, rank_d_count_formula(
                min(n, 2 * m), d, 2, max(n, 2 * m)))
            # purity: no nonzero dual matrix below rank d
            self.assertTrue(all(dist.get(r, 0) == 0 for r in range(1, d)))


class TestCSS(unittest.TestCase):
    def test_css_pairs(self):
        for n, m, dx, dz in [(3, 3, 2, 2), (3, 4, 2, 2), (4, 3, 2, 2),
                             (4, 4, 3, 2)]:
            field, cx, cz, _ = css_pair_search(n, m, dx, dz, seed=1)
            log_k, d_x, d_z, orth = css_parameters(field, cx, cz, n, m)
            self.assertTrue(orth)
            self.assertEqual((log_k, d_x, d_z),
                             (css_max_log_q_K(n, m, dx, dz), dx, dz))
            self.assertTrue(is_mrd(field, cx, n, m))
            self.assertTrue(is_mrd(field, cz, n, m))
            self.assertEqual(len(cx), 2 ** sector_check_size_exp(n, m, dz))
            self.assertEqual(len(cz), 2 ** sector_check_size_exp(n, m, dx))

    def test_css_pair_census_3x3(self):
        res = css_mrd_pair_census_f2(3, 3, 3)
        self.assertEqual(res["mrd_sectors"], 192)
        self.assertEqual(res["orthogonal_pairs"], 384)
        self.assertEqual(res["per_first_min"], 2)
        self.assertEqual(res["per_first_max"], 2)


class TestCensuses(unittest.TestCase):
    def test_isotropic_census_infeasible(self):
        res = census_isotropic_f2(3, 1)
        self.assertEqual([res[k]["isotropic"] for k in range(4)],
                         [1, 63, 315, 135])
        for k in range(3):
            self.assertEqual(list(res[k]["dist"].values()),
                             [res[k]["isotropic"]])
            self.assertEqual(list(res[k]["dist"])[0][1], 1)  # distance 1

    def test_sector_mrd_census(self):
        self.assertEqual(census_sector_mrd_f2(2, 3, 3)["mrd"], 48)
        self.assertEqual(census_sector_mrd_f2(2, 3, 3)["subspaces"], 1395)

    def test_additive_mrd_m2_f4(self):
        res = census_additive_mrd_m2_f4()
        self.assertEqual(res["subspaces"], 200787)
        self.assertEqual(res["additive_mrd"], 672)
        self.assertEqual(res["fq_linear"], 72)
        self.assertEqual(res["nonlinear"], 600)

    def test_nonlinear_css_equality_miniature(self):
        # q=4, n=m=2, (d_X,d_Z)=(2,1): C_X trivial, C_Z additive MRD
        # not F_4-linear; equality in the CSS bound still holds.
        res = census_additive_mrd_m2_f4()
        cz = res["example_nonlinear"]
        field4 = GF(2, 2)
        zero = ((0, 0), (0, 0))
        log_p_k, d_x, d_z, orth = additive_css_parameters(
            field4, [zero], cz, 2, 2)
        self.assertTrue(orth)
        self.assertEqual((d_x, d_z), (2, 1))
        self.assertEqual(log_p_k, 4)  # K = 2^4 = 4^2, log_4 K = 2 = bound
        self.assertEqual(css_max_log_q_K(2, 2, 2, 1), 2)
        self.assertFalse(is_fq_linear(field4, [flatten(A) for A in cz]))
        self.assertTrue(is_additive(field4, [flatten(A) for A in cz]))

    def test_gabidulin_point_censuses(self):
        big = GF(2, 4)
        tot = good = 0
        for P in itertools.permutations(range(1, 16), 3):
            if not independent_over_prime(big, list(P)):
                continue
            tot += 1
            if hermitian_conditions(big, 2, 2, list(P), 1)[0][0] == 0:
                good += 1
        self.assertEqual((tot, good), (2520, 720))
        tot = good = 0
        for g in itertools.permutations(range(1, 16), 4):
            if not independent_over_prime(big, list(g)):
                continue
            tot += 1
            if symplectic_moments(big, 2, list(g), 2)[1] == 0:
                good += 1
        self.assertEqual((tot, good), (20160, 2160))


if __name__ == "__main__":
    unittest.main()
