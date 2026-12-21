"""Exact small-case laboratory for quantum rank-metric codes.

Model (Matsumoto--Ozbudak, arXiv:2612.30645): Pauli errors on ``n``
layers of ``m`` qudits of dimension ``q`` are labelled by ``n x 2m``
matrices over ``F_q`` (first ``m`` columns = X part, last ``m`` = Z
part); the weight of an error is the ``F_q``-rank of its label matrix.
A stabilizer code is given by an additive (``F_p``-linear, ``q = p^e``)
check space ``C`` that is isotropic for the symplectic pairing

    <A, B> = sum_ij A[i][j] B[i][m+j] - A[i][m+j] B[i][j],

its dimension is ``K = q^(mn) / |C|`` and its minimum rank distance is
the minimum rank in ``C^perp \\ C``.  Everything here is exact integer
arithmetic over finite fields; no floating point anywhere.
"""

from itertools import combinations, product


# ----------------------------------------------------------------------
# Finite fields GF(p^e), elements encoded as base-p digit integers.
# ----------------------------------------------------------------------

def _is_prime(p):
    if p < 2:
        return False
    d = 2
    while d * d <= p:
        if p % d == 0:
            return False
        d += 1
    return True


def _poly_mod(a, mod, p):
    """Remainder of polynomial a (digit list, low first) modulo mod."""
    a = list(a)
    dm = len(mod) - 1
    inv_lead = pow(mod[-1], -1, p)
    while len(a) - 1 >= dm and any(a):
        da = len(a) - 1
        while da > 0 and a[da] == 0:
            da -= 1
        if da < dm:
            break
        coeff = a[da] * inv_lead % p
        shift = da - dm
        for i in range(dm + 1):
            a[shift + i] = (a[shift + i] - coeff * mod[i]) % p
    return a[:dm] + [0] * max(0, dm - len(a))


def _poly_mul_mod(a, b, mod, p):
    if not any(a) or not any(b):
        return [0] * (len(mod) - 1)
    prod = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            prod[i + j] = (prod[i + j] + x * y) % p
    return _poly_mod(prod, mod, p)


def _find_irreducible(p, e):
    """First monic irreducible polynomial of degree e over F_p (digit list)."""
    if e == 1:
        return [0, 1]
    for code in range(p ** e):
        digits, x = [], code
        for _ in range(e):
            digits.append(x % p)
            x //= p
        mod = digits + [1]
        # Rabin-style test: x^(p^e) = x mod f and gcd(x^(p^(e/d)) - x, f) = 1
        # for prime divisors d of e.  Small sizes: trial division is simpler
        # and fully exact.
        reducible = False
        for deg in range(1, e // 2 + 1):
            for c2 in range(p ** deg):
                dig2, y = [], c2
                for _ in range(deg):
                    dig2.append(y % p)
                    y //= p
                factor = dig2 + [1]
                if not any(_poly_mod(mod, factor, p)):
                    reducible = True
                    break
            if reducible:
                break
        if not reducible:
            return mod
    raise ValueError("no irreducible polynomial found")


class GF:
    """The field GF(p^e); elements are ints with base-p digits."""

    def __init__(self, p, e=1, modulus=None):
        if not _is_prime(p):
            raise ValueError("p must be prime")
        self.p, self.e, self.q = p, e, p ** e
        self.modulus = modulus if modulus is not None else _find_irreducible(p, e)
        self._digits = {}
        for a in range(self.q):
            dig, x = [], a
            for _ in range(e):
                dig.append(x % p)
                x //= p
            self._digits[a] = dig
        self._mul_table = None
        self._add_table = None
        if self.q <= 512:
            self._add_table = [[self._add_raw(a, b) for b in range(self.q)]
                               for a in range(self.q)]
            self._mul_table = [[self._mul_raw(a, b) for b in range(self.q)]
                               for a in range(self.q)]

    def digits(self, a):
        return list(self._digits[a])

    def from_digits(self, dig):
        return sum(d * self.p ** i for i, d in enumerate(dig))

    def _add_raw(self, a, b):
        return self.from_digits(
            [(x + y) % self.p for x, y in zip(self._digits[a], self._digits[b])])

    def add(self, a, b):
        if self._add_table is not None:
            return self._add_table[a][b]
        return self._add_raw(a, b)

    def neg(self, a):
        return self.from_digits([(-x) % self.p for x in self._digits[a]])

    def sub(self, a, b):
        return self.add(a, self.neg(b))

    def _mul_raw(self, a, b):
        if a == 0 or b == 0:
            return 0
        return self.from_digits(
            _poly_mul_mod(self._digits[a], self._digits[b], self.modulus, self.p))

    def mul(self, a, b):
        if self._mul_table is not None:
            return self._mul_table[a][b]
        return self._mul_raw(a, b)

    def pow(self, a, k):
        r = 1
        while k:
            if k & 1:
                r = self.mul(r, a)
            a = self.mul(a, a)
            k >>= 1
        return r

    def inv(self, a):
        if a == 0:
            raise ZeroDivisionError("inverse of 0")
        return self.pow(a, self.q - 2)

    def frobenius(self, a, times=1):
        """a -> a^(p^times)."""
        return self.pow(a, self.p ** times)

    def trace_to_prime(self, a):
        """Trace GF(p^e) -> F_p, returned as an element of GF(p^e)."""
        total, x = 0, a
        for _ in range(self.e):
            total = self.add(total, x)
            x = self.frobenius(x)
        return total

    def elements(self):
        return range(self.q)


# ----------------------------------------------------------------------
# Matrices over GF(q), tuples of tuples.
# ----------------------------------------------------------------------

def mat_rank(field, mat):
    rows = [list(r) for r in mat]
    if not rows:
        return 0
    ncols = len(rows[0])
    rank = 0
    for col in range(ncols):
        piv = next((i for i in range(rank, len(rows)) if rows[i][col] != 0), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        inv = field.inv(rows[rank][col])
        rows[rank] = [field.mul(inv, x) for x in rows[rank]]
        for i in range(len(rows)):
            if i != rank and rows[i][col] != 0:
                factor = rows[i][col]
                rows[i] = [field.sub(x, field.mul(factor, y))
                           for x, y in zip(rows[i], rows[rank])]
        rank += 1
        if rank == len(rows):
            break
    return rank


def flatten(mat):
    return tuple(x for row in mat for x in row)


def unflatten(vec, nrows, ncols):
    return tuple(tuple(vec[i * ncols:(i + 1) * ncols]) for i in range(nrows))


def transpose(mat):
    return tuple(tuple(mat[i][j] for i in range(len(mat)))
                 for j in range(len(mat[0])))


# ----------------------------------------------------------------------
# Bounds from the paper (abstract-level statements, exact integers).
# ----------------------------------------------------------------------

def max_log_q_K(n, m, d):
    """log_q of the largest K at distance d (may be <= 0)."""
    return m * n - max(n, 2 * m) * (d - 1)


def feasible_K_gt_1(n, m, d):
    """Distance d >= 1 occurs at some K > 1 iff max(n,2m)(d-1) < mn."""
    return max(n, 2 * m) * (d - 1) < m * n


def largest_d_for_log_q_K(n, m, log_q_K):
    """1 + floor((mn - log_q K) / max(n, 2m)) for 0 <= log_q K <= mn."""
    if not 0 <= log_q_K <= m * n:
        raise ValueError("log_q K out of range")
    return 1 + (m * n - log_q_K) // max(n, 2 * m)


def check_size_exp(n, m, d):
    """log_q |C| for a stabilizer code attaining the bound at distance d."""
    return max(n, 2 * m) * (d - 1)


def check_mrd_min_rank(n, m, d):
    """Minimum rank of the (additive MRD) check space at optimum, d >= 2."""
    return min(n, 2 * m) - d + 2


def css_max_log_q_K(n, m, d_x, d_z):
    """log_q K <= mn - max(m, n)(d_X + d_Z - 2) for additive CSS codes."""
    return m * n - max(m, n) * (d_x + d_z - 2)


def sector_check_size_exp(n, m, d_other):
    """log_q |C_X| at CSS equality is max(m,n)(d_Z - 1), and vice versa."""
    return max(m, n) * (d_other - 1)


def sector_mrd_min_rank(n, m, d_other):
    """Minimum rank of C_X at CSS equality (MRD in M_{n x m}(F_q))."""
    return min(n, m) - d_other + 2


def rank_singleton_max_size_exp(rows, cols, dmin):
    """log_q of the Singleton bound for rank-metric codes rows x cols."""
    if dmin < 1 or dmin > min(rows, cols):
        return None
    return max(rows, cols) * (min(rows, cols) - dmin + 1)


# ----------------------------------------------------------------------
# Subspaces / additive subgroups and pairings.
# ----------------------------------------------------------------------

def rref_basis(field, vecs):
    """Canonical RREF basis (tuple of tuples) of the F_q-span of vecs."""
    rows = [list(v) for v in vecs if any(v)]
    if not rows:
        return ()
    ncols = len(rows[0])
    rank = 0
    for col in range(ncols):
        piv = next((i for i in range(rank, len(rows)) if rows[i][col] != 0), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        inv = field.inv(rows[rank][col])
        rows[rank] = [field.mul(inv, x) for x in rows[rank]]
        for i in range(len(rows)):
            if i != rank and rows[i][col] != 0:
                factor = rows[i][col]
                rows[i] = [field.sub(x, field.mul(factor, y))
                           for x, y in zip(rows[i], rows[rank])]
        rank += 1
        if rank == len(rows):
            break
    return tuple(tuple(r) for r in rows[:rank])


def span(field, basis):
    """All F_q-linear combinations of basis (list of tuples)."""
    out = [tuple(0 for _ in basis[0])] if basis else [()]
    for b in basis:
        out = [tuple(field.add(x, field.mul(c, y)) for x, y in zip(v, b))
               for v in out for c in range(field.q)]
    return out


def additive_span(field, basis):
    """All F_p-linear combinations (additive subgroup generated by basis)."""
    if not basis:
        return [()]
    out = [tuple(0 for _ in basis[0])]
    for b in basis:
        out = [tuple(field.add(x, field.mul(c, y)) for x, y in zip(v, b))
               for v in out for c in range(field.p)]
    return out


def is_additive(field, code):
    s = set(code)
    zero = tuple(0 for _ in code[0]) if code else ()
    return zero in s and all(
        tuple(field.add(x, y) for x, y in zip(a, b)) in s
        for a in code for b in code)


def is_fq_linear(field, code):
    s = set(code)
    return is_additive(field, code) and all(
        tuple(field.mul(c, x) for x in a) in s
        for a in code for c in range(field.q))


def symplectic_pairing(field, A, B, m):
    """<A,B> for n x 2m label matrices A, B (X part | Z part)."""
    total = 0
    for i in range(len(A)):
        for j in range(m):
            total = field.add(total, field.mul(A[i][j], B[i][m + j]))
            total = field.sub(total, field.mul(A[i][m + j], B[i][j]))
    return total


def trace_pairing(field, A, B):
    """sum_ij A[i][j] B[i][j] for same-shape matrices."""
    total = 0
    for ra, rb in zip(A, B):
        for x, y in zip(ra, rb):
            total = field.add(total, field.mul(x, y))
    return total


def dual_basis(field, basis, ambient_dim, pairing_vec):
    """Basis of {v : pairing_vec(v, b) = 0 for all b in basis}.

    pairing_vec(u, v) must be F_q-bilinear in u.  Solved exactly by
    building the constraint matrix column by column.
    """
    if not basis:
        return tuple(tuple(1 if i == j else 0 for i in range(ambient_dim))
                     for j in range(ambient_dim))
    # constraint matrix M[i][j] = pairing(e_j, basis[i])
    constraints = []
    for b in basis:
        row = []
        for j in range(ambient_dim):
            e = tuple(1 if k == j else 0 for k in range(ambient_dim))
            row.append(pairing_vec(e, b))
        constraints.append(row)
    # nullspace of constraints via RREF
    rows = [list(r) for r in constraints]
    pivots = []
    rank = 0
    for col in range(ambient_dim):
        piv = next((i for i in range(rank, len(rows)) if rows[i][col] != 0), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        inv = field.inv(rows[rank][col])
        rows[rank] = [field.mul(inv, x) for x in rows[rank]]
        for i in range(len(rows)):
            if i != rank and rows[i][col] != 0:
                factor = rows[i][col]
                rows[i] = [field.sub(x, field.mul(factor, y))
                           for x, y in zip(rows[i], rows[rank])]
        pivots.append(col)
        rank += 1
        if rank == len(rows):
            break
    free = [c for c in range(ambient_dim) if c not in pivots]
    basis_out = []
    for f in free:
        v = [0] * ambient_dim
        v[f] = 1
        for i, pc in enumerate(pivots):
            v[pc] = field.neg(rows[i][f])
        basis_out.append(tuple(v))
    return tuple(basis_out)


def min_rank_nonzero(field, mats):
    ranks = [mat_rank(field, A) for A in mats if any(any(r) for r in A)]
    return min(ranks) if ranks else None


def rank_distribution(field, mats):
    dist = {}
    for A in mats:
        r = mat_rank(field, A)
        dist[r] = dist.get(r, 0) + 1
    return dist


def is_mrd(field, mats, rows, cols):
    """Additive MRD test: size meets the rank Singleton bound at dmin."""
    dmin = min_rank_nonzero(field, mats)
    if dmin is None:
        return False
    exp = rank_singleton_max_size_exp(rows, cols, dmin)
    return exp is not None and len(mats) == field.q ** exp


# ----------------------------------------------------------------------
# Stabilizer / CSS code parameters from explicit check spaces.
# ----------------------------------------------------------------------

def stabilizer_parameters(field, check_mats, n, m):
    """(log_q K, distance or None, isotropic?) for an F_q-linear check
    space given by its list of n x 2m matrices (must be the full space).
    Distance is None when C^perp = C (K = 1)."""
    basis = rref_basis(field, [flatten(A) for A in check_mats])
    ambient = 2 * m * n
    pairing_vec = lambda u, v: symplectic_pairing(
        field, unflatten(u, n, 2 * m), unflatten(v, n, 2 * m), m)
    isotropic = all(symplectic_pairing(field, A, B, m) == 0
                    for A in check_mats for B in check_mats)
    dual = dual_basis(field, basis, ambient, pairing_vec)
    check_set = set(flatten(A) for A in check_mats)
    diff = [unflatten(v, n, 2 * m) for v in span(field, dual)
            if v not in check_set]
    distance = min_rank_nonzero(field, diff) if diff else None
    # |C| = q^dim, K = q^(mn) / |C|; require |C| a power of q
    log_size = 0
    size = len(check_mats)
    while size > 1:
        if size % field.q:
            raise ValueError("|C| is not a power of q")
        size //= field.q
        log_size += 1
    return m * n - log_size, distance, isotropic


def css_parameters(field, cx_mats, cz_mats, n, m):
    """(log_q K, d_X, d_Z, orthogonal?) for F_q-linear sector checks.

    C_X, C_Z are subspaces of M_{n x m}(F_q); orthogonality is
    trace-pairing C_X _|_ C_Z.  d_X = min rank in C_Z^perp \\ C_X,
    d_Z = min rank in C_X^perp \\ C_Z (None if the difference is empty).
    """
    ambient = n * m
    pairing_vec = lambda u, v: trace_pairing(
        field, unflatten(u, n, m), unflatten(v, n, m))
    orthogonal = all(trace_pairing(field, A, B) == 0
                     for A in cx_mats for B in cz_mats)

    def sector_distance(check_other, check_self):
        basis = rref_basis(field, [flatten(A) for A in check_other])
        dual = dual_basis(field, basis, ambient, pairing_vec)
        self_set = set(flatten(A) for A in check_self)
        diff = [unflatten(v, n, m) for v in span(field, dual)
                if v not in self_set]
        return min_rank_nonzero(field, diff) if diff else None

    d_x = sector_distance(cz_mats, cx_mats)
    d_z = sector_distance(cx_mats, cz_mats)

    def log_q_size(mats):
        size, e = len(mats), 0
        while size > 1:
            if size % field.q:
                raise ValueError("sector size is not a power of q")
            size //= field.q
            e += 1
        return e

    log_k = m * n - log_q_size(cx_mats) - log_q_size(cz_mats)
    return log_k, d_x, d_z, orthogonal


# ----------------------------------------------------------------------
# Gabidulin codes (q prime) and coordinate transforms.
# ----------------------------------------------------------------------

def gabidulin_code(p, rows, cols, k):
    """Gabidulin MRD code in M_{rows x cols}(F_p), p prime.

    Linearized polynomials f(x) = sum_{i<k} a_i x^(p^i) with coefficients
    in GF(p^cols) (when rows <= cols), evaluated at ``rows`` F_p-linearly
    independent points of GF(p^cols); each value expanded in the polynomial
    basis.  Dimension cols*k over F_p, minimum rank rows-k+1.
    For rows > cols the transpose construction is used.
    Returns (field_Fp, list of matrices).
    """
    if rows > cols:
        field, mats = gabidulin_code(p, cols, rows, k)
        return field, [transpose(A) for A in mats]
    if not 1 <= k <= rows:
        raise ValueError("need 1 <= k <= rows")
    big = GF(p, cols)
    points = [p ** i for i in range(rows)]  # 1, x, x^2, ... independent
    field = GF(p, 1)
    mats = []
    for coeffs in product(range(big.q), repeat=k):
        mat = []
        for g in points:
            val = 0
            for i, a in enumerate(coeffs):
                if a:
                    val = big.add(val, big.mul(a, big.frobenius(g, i)))
            mat.append(tuple(big.digits(val)))
        mats.append(tuple(mat))
    return field, mats


def apply_column_transform(field, mats, transform):
    """Right-multiply every matrix by the square matrix ``transform``."""
    t = len(transform)
    out = []
    for A in mats:
        new = []
        for row in A:
            new.append(tuple(
                _dot(field, row, [transform[i][j] for i in range(t)])
                for j in range(t)))
        out.append(tuple(new))
    return out


def _dot(field, u, v):
    total = 0
    for x, y in zip(u, v):
        total = field.add(total, field.mul(x, y))
    return total


def gl_matrices(field, dim):
    """All invertible dim x dim matrices over field (small dim only)."""
    for entries in product(range(field.q), repeat=dim * dim):
        mat = unflatten(entries, dim, dim)
        if mat_rank(field, mat) == dim:
            yield mat


def find_isotropic_transforms(field, mats, n, m, limit=None):
    """Column transforms T (2m x 2m) making the transformed code isotropic.

    Returns (count, examples).  Exhaustive over GL(2m, q); only feasible
    for 2m <= 4 over F_2 or similarly small cases.
    """
    count, examples = 0, []
    basis = [flatten(A) for A in rref_mats(field, mats)]
    for transform in gl_matrices(field, 2 * m):
        transformed = apply_column_transform(
            field, [unflatten(v, n, 2 * m) for v in basis], transform)
        if all(symplectic_pairing(field, A, B, m) == 0
               for A in transformed for B in transformed):
            count += 1
            if limit is None or len(examples) < limit:
                examples.append(transform)
    return count, examples


def rref_mats(field, mats):
    if not mats:
        return []
    rows, cols = len(mats[0]), len(mats[0][0])
    return [unflatten(v, rows, cols)
            for v in rref_basis(field, [flatten(A) for A in mats])]


# ----------------------------------------------------------------------
# Exhaustive subspace census over F_2 (bit-packed) and general F_q.
# ----------------------------------------------------------------------

def subspaces_f2(ambient_dim, k):
    """All k-dim subspaces of F_2^ambient_dim as tuples of basis ints
    in RREF (each basis vector an int bitmask, pivot = lowest set bit
    convention via combinations of pivot positions)."""
    for pivots in combinations(range(ambient_dim), k):
        free = [c for c in range(ambient_dim) if c not in pivots]
        slots = [(i, c) for i in range(k) for c in free if c > pivots[i]]
        for bits in range(1 << len(slots)):
            basis = [1 << pivots[i] for i in range(k)]
            for idx, (i, c) in enumerate(slots):
                if bits >> idx & 1:
                    basis[i] |= 1 << c
            yield tuple(basis)


def span_f2(basis):
    out = [0]
    for b in basis:
        out += [x ^ b for x in out]
    return out


def gaussian_binomial(n, k, q=2):
    if k < 0 or k > n:
        return 0
    num = den = 1
    for i in range(k):
        num *= q ** (n - i) - 1
        den *= q ** (k - i) - 1
    return num // den


# ----------------------------------------------------------------------
# Older erasure bounds compared in the paper (Section 3).
# ----------------------------------------------------------------------

def row_bound(n, m, d):
    return m * n - 2 * m * (d - 1)


def whole_cell_bound(n, m, d):
    return n * (m - 2 * ((d - 1) // 2))


def mixed_bound(n, m, d):
    """Kim et al. mixed cell-row/column bound, equation (6)."""
    if d % 2 == 1:
        return n * (m - d + 1)
    return (n - 2) * (m - d + 2)


def css_gap(n, m, d):
    """Equation (8): k_optimal - k_CSS lower bound at distance d."""
    return (2 * max(m, n) - max(n, 2 * m)) * (d - 1)


def rank_d_count_formula(N, d, q, L):
    """Corollary 3.4 / Lemma 3.10: number of rank-d matrices in C^perp
    for an optimal stabilizer code, N=min(n,2m), L=max(n,2m)."""
    return gaussian_binomial(N, d, q) * (q ** L - 1)


def largest_d_for_K(n, m, K, q):
    """Largest d with K <= q^(mn - max(n,2m)(d-1)), exact integer form
    of 1 + floor((mn - log_q K)/max(n,2m)) for 2 <= K <= q^(mn)."""
    if not 2 <= K <= q ** (m * n):
        raise ValueError("K out of range")
    d = 1
    while K <= q ** max_log_q_K(n, m, d + 1) if max_log_q_K(n, m, d + 1) >= 0 else False:
        d += 1
    return d


# ----------------------------------------------------------------------
# Scaled-trace expansions and self-orthogonal Gabidulin constructions
# (paper Sections 4-5; q prime in this implementation).
# ----------------------------------------------------------------------

def _coords_over_prime(big, a):
    return big.digits(a)


def _rank_over_prime(big, elements):
    field = GF(big.p, 1)
    return len(rref_basis(field, [tuple(big.digits(a)) for a in elements]))


def independent_over_prime(big, elements):
    if big.p == 2:
        pivots = []
        for a in elements:
            x = a
            while x:
                hb = x.bit_length() - 1
                found = [pv for pv in pivots if pv.bit_length() - 1 == hb]
                if not found:
                    pivots.append(x)
                    break
                x ^= found[0]
            else:
                return False
        return len(pivots) == len(elements)
    return _rank_over_prime(big, elements) == len(elements)


def subfield_elements(big, q, sub_deg):
    """Elements of GF(q^sub_deg) inside big = GF(q^(2*sub_deg)), q prime."""
    return [a for a in range(big.q) if big.pow(a, q ** sub_deg) == a]


def trace_sub_to_prime(big, q, sub_deg, y):
    """Tr_{F_{q^sub_deg}/F_q}(y) for y in the subfield; returns F_q digit."""
    total, x = 0, y
    for _ in range(sub_deg):
        total = big.add(total, x)
        x = big.pow(x, q)
    dig = big.digits(total)
    if any(dig[1:]):
        raise ValueError("trace did not land in prime field")
    return dig[0]


def scaled_trace_basis(big, q, deg):
    """Basis beta of GF(q^deg)/F_q and gamma with
    Tr(gamma * beta_i * beta_j) = delta_ij (equation (12)/(13)).

    Here big must be GF(q^deg) itself (deg = big.e, q = big.p prime),
    or, for the row expansion, beta/gamma live in the subfield
    F_{q^m} of GF(q^(2m)) and are found by scaled_trace_subfield_basis.
    """
    if big.e != deg or big.p != q:
        raise ValueError("big must be GF(q^deg) with q prime")
    beta = [q ** i for i in range(deg)]  # 1, x, x^2, ...
    gamma = _solve_gamma(big, q, deg, beta, trace_sub_to_prime)
    return beta, gamma


def _solve_gamma(big, q, deg, beta, trace_fn):
    """Solve Tr(gamma beta_i beta_j) = delta_ij for gamma in span(beta)."""
    field = GF(q, 1)
    # unknowns: coefficients of gamma in basis beta; equations (i,j), i<=j
    equations, rhs = [], []
    for i in range(deg):
        for j in range(deg):
            row = [trace_fn(big, q, deg, big.mul(big.mul(beta[k], beta[i]), beta[j]))
                   for k in range(deg)]
            equations.append(row)
            rhs.append(1 if i == j else 0)
    # Gaussian elimination (overdetermined but consistent)
    rows = [row[:] + [rhs[t]] for t, row in enumerate(equations)]
    pivots, rank = [], 0
    for col in range(deg):
        piv = next((r for r in range(rank, len(rows)) if rows[r][col] != 0), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        inv = field.inv(rows[rank][col])
        rows[rank] = [field.mul(inv, x) for x in rows[rank]]
        for r in range(len(rows)):
            if r != rank and rows[r][col] != 0:
                factor = rows[r][col]
                rows[r] = [field.sub(x, field.mul(factor, y))
                           for x, y in zip(rows[r], rows[rank])]
        pivots.append(col)
        rank += 1
    if len(pivots) != deg:
        return None
    coeffs = [0] * deg
    for r, col in enumerate(pivots):
        coeffs[col] = rows[r][deg]
    gamma = 0
    for c, b in zip(coeffs, beta):
        if c:
            gamma = big.add(gamma, big.mul(c, b))
    # verify
    for i in range(deg):
        for j in range(deg):
            val = trace_fn(big, q, deg, big.mul(big.mul(gamma, beta[i]), beta[j]))
            if val != (1 if i == j else 0):
                return None
    return gamma


def scaled_trace_subfield_basis(big, q, m):
    """beta basis of F_{q^m}/F_q (elements of big=GF(q^(2m))) and gamma
    in F_{q^m} with Tr_{F_{q^m}/F_q}(gamma beta_i beta_j) = delta_ij."""
    sub = subfield_elements(big, q, m)
    field = GF(q, 1)
    basis_vecs = rref_basis(field, [tuple(big.digits(a)) for a in sub])
    beta = [big.from_digits(list(v)) for v in basis_vecs]
    if len(beta) != m:
        raise ValueError("subfield basis has wrong size")
    gamma = _solve_gamma(big, q, m, beta, trace_sub_to_prime)
    return beta, gamma


def gabidulin_eval(big, q, points, ell, s=1):
    """G_ell(points): list of vectors over big=GF(q^t), f(x)=sum a_j
    sigma^j(x), sigma(x)=x^(q^s), a_j in big.  Size q^(t*ell)."""
    if ell == 0:
        return [tuple(0 for _ in points)]
    out = []
    for coeffs in product(range(big.q), repeat=ell):
        vec = []
        for g in points:
            val = 0
            for j, a in enumerate(coeffs):
                if a:
                    val = big.add(val, big.mul(a, big.pow(g, q ** (s * j))))
            vec.append(val)
        out.append(tuple(vec))
    return out


def hermitian_conditions(big, q, m, points, ell, s=1):
    """Matrix of sums sum_i sigma^u(P_i) * conj(sigma^v(P_i)), u,v<ell,
    conj(a)=a^(q^m).  G_ell(points) is Hermitian self-orthogonal iff
    every entry is 0."""
    cond = []
    for u in range(ell):
        row = []
        for v in range(ell):
            total = 0
            for g in points:
                a = big.pow(g, q ** (s * u))
                b = big.pow(big.pow(g, q ** (s * v)), q ** m)
                total = big.add(total, big.mul(a, b))
            row.append(total)
        cond.append(row)
    return cond


def symplectic_moments(big, q, g, m, s=1):
    """mu_t(g) = <g, g^[t]>_s for t=0..m-1, g in big^(2m)."""
    moments = []
    for t in range(m):
        total = 0
        for j in range(m):
            x, z = g[j], g[m + j]
            x2 = big.pow(g[j], q ** (s * t))
            z2 = big.pow(g[m + j], q ** (s * t))
            total = big.add(total, big.sub(big.mul(x, z2), big.mul(z, x2)))
        moments.append(total)
    return moments


def psi_col(big, q, u, n, m, beta, gamma):
    """Column expansion (17): u=(x|z) in GF(q^n)^(2m) -> n x 2m matrix
    over F_q, entry (i,j) = Tr(gamma beta_i u_j)."""
    mat = []
    for i in range(n):
        row = []
        for j in range(2 * m):
            row.append(trace_sub_to_prime(
                big, q, n, big.mul(big.mul(gamma, beta[i]), u[j])))
        mat.append(tuple(row))
    return tuple(mat)


def psi_row(big, q, c, n, m, beta, gamma, theta):
    """Row expansion (16): c in GF(q^(2m))^n -> n x 2m matrix over F_q.

    Decompose c_j = theta x_j + conj(theta) gamma z_j with x_j, z_j in
    F_{q^m}; X block entry (j,i)=Tr(gamma beta_i x_j), Z block likewise
    with z_j.  beta/gamma from scaled_trace_subfield_basis.
    """
    theta_bar = big.pow(theta, q ** m)
    # solve [theta, theta_bar*gamma; theta_bar, theta*gamma] [x;z] = [c; conj(c)]
    a11, a12 = theta, big.mul(theta_bar, gamma)
    a21, a22 = theta_bar, big.mul(theta, gamma)
    det = big.sub(big.mul(a11, a22), big.mul(a12, a21))
    det_inv = big.inv(det)
    mat = []
    for cj in c:
        cj_bar = big.pow(cj, q ** m)
        x = big.mul(det_inv, big.sub(big.mul(a22, cj), big.mul(a12, cj_bar)))
        z = big.mul(det_inv, big.sub(big.mul(a11, cj_bar), big.mul(a21, cj)))
        if big.pow(x, q ** m) != x or big.pow(z, q ** m) != z:
            raise ValueError("decomposition left the subfield")
        row = [trace_sub_to_prime(big, q, m, big.mul(big.mul(gamma, beta[i]), x))
               for i in range(m)]
        row += [trace_sub_to_prime(big, q, m, big.mul(big.mul(gamma, beta[i]), z))
                for i in range(m)]
        mat.append(tuple(row))
    return tuple(mat)


def find_normal_theta(big, q, m):
    """theta in GF(q^(2m)) with (theta, conj(theta)) a basis over F_{q^m}."""
    for theta in range(1, big.q):
        theta_bar = big.pow(theta, q ** m)
        # independent over subfield iff theta/theta_bar not in subfield
        ratio = big.mul(theta, big.inv(theta_bar)) if theta_bar else None
        if ratio is not None and big.pow(ratio, q ** m) != ratio:
            return theta
    raise ValueError("no normal theta found")


def construct_optimal_check(n, m, d, q=2, seed=0, max_trials=200000):
    """Optimal F_q-linear check space at distance d (q prime), following
    Theorems 5.2 (n<=2m, Hermitian) and 5.5 (n>=2m, symplectic).

    Random search (seeded) for evaluation points satisfying the exact
    self-orthogonality conditions; the returned matrices are then
    verified by the caller.  Returns (field, mats, info dict).
    """
    import random
    rng = random.Random(seed)
    ell = d - 1
    if ell < 1 or not feasible_K_gt_1(n, m, d):
        raise ValueError("need feasible d >= 2")
    field = GF(q, 1)
    if n <= 2 * m:
        big = GF(q, 2 * m)
        beta, gamma = find_scaled_trace_subfield_basis_v2(big, q, m, seed=seed)
        theta = find_normal_theta(big, q, m)
        for trial in range(max_trials):
            points = [rng.randrange(big.q) for _ in range(n)]
            cond = hermitian_conditions(big, q, m, points, ell)
            if any(any(row) for row in cond):
                continue
            if not independent_over_prime(big, points):
                continue
            code = gabidulin_eval(big, q, points, ell)
            mats = [psi_row(big, q, c, n, m, beta, gamma, theta) for c in code]
            return field, mats, {"regime": "hermitian-row", "points": points,
                                 "trials": trial + 1, "ell": ell}
        raise RuntimeError("no Hermitian self-orthogonal points found")
    else:
        big = GF(q, n)
        beta, gamma = find_scaled_trace_basis_v2(big, q, n, seed=seed)
        for trial in range(max_trials):
            g = [rng.randrange(big.q) for _ in range(2 * m)]
            moments = symplectic_moments(big, q, g, m)
            if any(moments[t] != 0 for t in range(1, ell)):
                continue
            if not independent_over_prime(big, g):
                continue
            code = gabidulin_eval(big, q, g, ell)
            mats = [psi_col(big, q, u, n, m, beta, gamma) for u in code]
            return field, mats, {"regime": "symplectic-col", "points": g,
                                 "trials": trial + 1, "ell": ell,
                                 "moments": moments}
        raise RuntimeError("no symplectic self-orthogonal points found")


def is_split_css(field, check_mats, n, m):
    """True iff C = C_X x C_Z in the given coordinates, tested via
    C = (C cap (M x 0)) + (C cap (0 x M)) as sets."""
    check_set = set(check_mats)
    x_part = set()
    z_part = set()
    zero = tuple(tuple(0 for _ in range(m)) for _ in range(n))
    for A in check_mats:
        ax = tuple(row[:m] for row in A)
        az = tuple(row[m:] for row in A)
        if all(not any(r) for r in az):
            x_part.add(ax)
        if all(not any(r) for r in ax):
            z_part.add(az)
    rebuilt = set()
    for ax in x_part:
        for az in z_part:
            rebuilt.add(tuple(ax[i] + az[i] for i in range(n)))
    return rebuilt == check_set


# ----------------------------------------------------------------------
# Additive (F_p-linear) parameters by brute-force dual enumeration.
# ----------------------------------------------------------------------

def symplectic_pairing_trace(field, A, B, m):
    """Trace form (1): Tr_{F_q/F_p} of the F_q-valued pairing, as F_p digit."""
    val = symplectic_pairing(field, A, B, m)
    total, x = 0, val
    for _ in range(field.e):
        total = field.add(total, x)
        x = field.frobenius(x)
    dig = field.digits(total)
    if any(dig[1:]):
        raise ValueError("trace did not land in prime field")
    return dig[0]


def trace_pairing_trace(field, A, B):
    val = trace_pairing(field, A, B)
    total, x = 0, val
    for _ in range(field.e):
        total = field.add(total, x)
        x = field.frobenius(x)
    dig = field.digits(total)
    if any(dig[1:]):
        raise ValueError("trace did not land in prime field")
    return dig[0]


def _all_mats(field, rows, cols):
    for entries in product(range(field.q), repeat=rows * cols):
        yield unflatten(entries, rows, cols)


def additive_stabilizer_parameters(field, check_mats, n, m):
    """(log_p K, distance, isotropic) by enumerating all label matrices.
    Only feasible when q^(2mn) is small."""
    check_set = set(check_mats)
    dual = [A for A in _all_mats(field, n, 2 * m)
            if all(symplectic_pairing_trace(field, A, B, m) == 0
                   for B in check_mats)]
    isotropic = check_set <= set(dual)
    diff = [A for A in dual if A not in check_set]
    distance = min_rank_nonzero(field, diff) if diff else None
    # K = q^(mn)/|C|; log_p K = e*mn - log_p|C|
    size, log_p_size = len(check_mats), 0
    while size > 1:
        if size % field.p:
            raise ValueError("|C| is not a power of p")
        size //= field.p
        log_p_size += 1
    return field.e * m * n - log_p_size, distance, isotropic


def additive_css_parameters(field, cx_mats, cz_mats, n, m):
    """(log_p K, d_X, d_Z, orthogonal) by enumerating sector matrices."""
    sector = list(_all_mats(field, n, m))
    cx_set, cz_set = set(cx_mats), set(cz_mats)
    orthogonal = all(trace_pairing_trace(field, A, B) == 0
                     for A in cx_mats for B in cz_mats)
    cz_dual = [A for A in sector
               if all(trace_pairing_trace(field, A, B) == 0 for B in cz_mats)]
    cx_dual = [A for A in sector
               if all(trace_pairing_trace(field, A, B) == 0 for B in cx_mats)]
    d_x = min_rank_nonzero(field, [A for A in cz_dual if A not in cx_set])
    d_z = min_rank_nonzero(field, [A for A in cx_dual if A not in cz_set])

    def log_p_size(mats):
        size, e = len(mats), 0
        while size > 1:
            if size % field.p:
                raise ValueError("sector size is not a power of p")
            size //= field.p
            e += 1
        return e

    log_p_k = field.e * m * n - log_p_size(cx_mats) - log_p_size(cz_mats)
    return log_p_k, d_x, d_z, orthogonal


def find_scaled_trace_basis(big, q, deg, seed=0, max_trials=10000):
    """Random search for beta basis of GF(q^deg)/F_q (big = GF(q^deg),
    q prime) and gamma with Tr(gamma beta_i beta_j) = delta_ij
    (Lemma 4.1).  The polynomial basis need not work; a random basis
    plus exact linear solve for gamma does."""
    import random
    rng = random.Random(seed)
    for _ in range(max_trials):
        beta = [rng.randrange(big.q) for _ in range(deg)]
        if not independent_over_prime(big, beta):
            continue
        gamma = _solve_gamma(big, q, deg, beta, trace_sub_to_prime)
        if gamma:
            return beta, gamma
    raise RuntimeError("no scaled trace basis found")


def find_scaled_trace_subfield_basis(big, q, m, seed=0, max_trials=10000):
    """As above with beta, gamma in the subfield F_{q^m} of GF(q^(2m))."""
    import random
    rng = random.Random(seed)
    sub = subfield_elements(big, q, m)
    for _ in range(max_trials):
        beta = [rng.choice(sub) for _ in range(m)]
        if not independent_over_prime(big, beta):
            continue
        gamma = _solve_gamma(big, q, m, beta, trace_sub_to_prime)
        if gamma:
            return beta, gamma
    raise RuntimeError("no scaled trace subfield basis found")


def _nullspace_basis(field, rows, ncols):
    """Basis of {x : row . x = 0 for all rows} over field."""
    rows = [list(r) for r in rows]
    pivots, rank = [], 0
    for col in range(ncols):
        piv = next((i for i in range(rank, len(rows)) if rows[i][col] != 0), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        inv = field.inv(rows[rank][col])
        rows[rank] = [field.mul(inv, x) for x in rows[rank]]
        for i in range(len(rows)):
            if i != rank and rows[i][col] != 0:
                factor = rows[i][col]
                rows[i] = [field.sub(x, field.mul(factor, y))
                           for x, y in zip(rows[i], rows[rank])]
        pivots.append(col)
        rank += 1
        if rank == len(rows):
            break
    out = []
    for f in range(ncols):
        if f in pivots:
            continue
        v = [0] * ncols
        v[f] = 1
        for i, pc in enumerate(pivots):
            v[pc] = field.neg(rows[i][f])
        out.append(tuple(v))
    return out


def _orthonormal_basis(big, q, space_basis, gamma, deg):
    """Basis beta of span(space_basis) with Tr(gamma beta_i beta_j)=delta_ij,
    by backtracking Gram-Schmidt for the symmetric form B(x,y)=Tr(gamma xy).
    space_basis elements are in big; trace is over GF(q^deg)/F_q."""
    field = GF(q, 1)

    def B(x, y):
        return trace_sub_to_prime(big, q, deg, big.mul(big.mul(gamma, x), y))

    def combos(basis):
        for coeffs in product(range(q), repeat=len(basis)):
            if not any(coeffs):
                continue
            total = 0
            for c, b in zip(coeffs, basis):
                if c:
                    total = big.add(total, big.mul(c, b))
            yield total

    def rec(basis):
        if not basis:
            return []
        for e in combos(basis):
            bee = B(e, e)
            if bee == 0:
                continue
            # scale e so B(e,e)=1 if bee is a square in F_q
            scale = next((s for s in range(1, q)
                          if field.mul(field.mul(s, s), bee) == 1), None)
            if scale is None:
                continue
            e = big.mul(scale, e)
            constraint = [[B(e, w) for w in basis]]
            null = _nullspace_basis(field, constraint, len(basis))
            sub_basis = []
            for coeffs in null:
                total = 0
                for c, w in zip(coeffs, basis):
                    if c:
                        total = big.add(total, big.mul(c, w))
                sub_basis.append(total)
            rest = rec(sub_basis)
            if rest is not None:
                return [e] + rest
        return None

    return rec(list(space_basis))


def find_scaled_trace_basis_v2(big, q, deg, seed=0):
    """Constructive scaled trace-orthogonal basis of GF(q^deg)/F_q."""
    import random
    rng = random.Random(seed)
    space_basis = [q ** i for i in range(deg)]
    gammas = [1] if q % 2 == 0 else [rng.randrange(1, big.q) for _ in range(64)]
    for gamma in gammas:
        beta = _orthonormal_basis(big, q, space_basis, gamma, deg)
        if beta is not None:
            return beta, gamma
    raise RuntimeError("no scaled trace basis found")


def find_scaled_trace_subfield_basis_v2(big, q, m, seed=0):
    """Constructive scaled trace-orthogonal basis of F_{q^m}/F_q inside
    big = GF(q^(2m)); beta and gamma lie in the subfield."""
    import random
    rng = random.Random(seed)
    sub = subfield_elements(big, q, m)
    field = GF(q, 1)
    basis_vecs = rref_basis(field, [tuple(big.digits(a)) for a in sub])
    space_basis = [big.from_digits(list(v)) for v in basis_vecs]
    gammas = [1] if q % 2 == 0 else [rng.choice(sub[1:]) for _ in range(64)]
    for gamma in gammas:
        beta = _orthonormal_basis(big, q, space_basis, gamma, m)
        if beta is not None:
            return beta, gamma
    raise RuntimeError("no scaled trace subfield basis found")


def stabilizer_certificate(field, check_mats, n, m, seed=0, witness_trials=20000):
    """Certificate-style verification for larger optimal check spaces:
    isotropy on a basis, |C|, min rank of C, MRD test, and an explicit
    rank-d witness in C^perp \\ C found by random dual combinations.
    Distance then follows from Theorem 3.11 (MRD + isotropic + optimal
    size), instead of enumerating all of C^perp.  q prime."""
    import random
    rng = random.Random(seed)
    basis_mats = rref_mats(field, check_mats)
    isotropic = all(symplectic_pairing(field, A, B, m) == 0
                    for A in basis_mats for B in basis_mats)
    basis = rref_basis(field, [flatten(A) for A in check_mats])
    ambient = 2 * m * n
    pairing_vec = lambda u, v: symplectic_pairing(
        field, unflatten(u, n, 2 * m), unflatten(v, n, 2 * m), m)
    dual = dual_basis(field, basis, ambient, pairing_vec)
    check_set = set(flatten(A) for A in check_mats)
    min_rank_c = min_rank_nonzero(field, check_mats)
    d_claimed = min(n, 2 * m) - min_rank_c + 2 if min_rank_c else None
    witness = None
    if d_claimed and d_claimed >= 1:
        for _ in range(witness_trials):
            coeffs = [rng.randrange(field.q) for _ in dual]
            vec = tuple(
                sum(field.mul(coeffs[k], dual[k][i]) for k in range(len(dual))) % field.q
                if field.e == 1 else None
                for i in range(ambient))
            if vec in check_set:
                continue
            mat = unflatten(vec, n, 2 * m)
            if mat_rank(field, mat) == d_claimed:
                witness = mat
                break
    size, log_size = len(check_mats), 0
    while size > 1:
        size //= field.q
        log_size += 1
    return {
        "log_q_K": m * n - log_size,
        "isotropic": isotropic,
        "min_rank_C": min_rank_c,
        "is_mrd": is_mrd(field, check_mats, n, 2 * m),
        "d_claimed": d_claimed,
        "witness_rank": mat_rank(field, witness) if witness else None,
        "split_css": is_split_css(field, check_mats, n, m),
    }


def is_split_css_basis(field, basis_mats, n, m):
    """C = C_X x C_Z iff dim(C cap (M x 0)) + dim(C cap (0 x M)) = dim C."""
    basis = rref_basis(field, [flatten(A) for A in basis_mats])
    dim = len(basis)
    # intersection dims: nullspace of projection to Z part / X part
    def proj_rank(part):
        vecs = []
        for v in basis:
            mat = unflatten(v, n, 2 * m)
            if part == "z":
                vecs.append(flatten(tuple(row[m:] for row in mat)))
            else:
                vecs.append(flatten(tuple(row[:m] for row in mat)))
        return len(rref_basis(field, vecs))
    dim_x_only = dim - proj_rank("z")   # kernel of Z projection
    dim_z_only = dim - proj_rank("x")
    return dim_x_only + dim_z_only == dim


def construct_optimal_basis(n, m, d, q=2, seed=0, max_trials=200000):
    """Basis (over F_q) of the optimal check space, without enumerating
    all of C.  Same point search as construct_optimal_check."""
    import random
    rng = random.Random(seed)
    ell = d - 1
    if ell < 1 or not feasible_K_gt_1(n, m, d):
        raise ValueError("need feasible d >= 2")
    field = GF(q, 1)
    if n <= 2 * m:
        big = GF(q, 2 * m)
        beta, gamma = find_scaled_trace_subfield_basis_v2(big, q, m, seed=seed)
        theta = find_normal_theta(big, q, m)
        for trial in range(max_trials):
            points = [rng.randrange(big.q) for _ in range(n)]
            if any(any(row) for row in hermitian_conditions(big, q, m, points, ell)):
                continue
            if not independent_over_prime(big, points):
                continue
            basis_mats = []
            for j in range(ell):
                for a in [q ** i for i in range(2 * m)]:
                    coeffs = [0] * ell
                    coeffs[j] = a
                    vec = tuple(
                        big.mul(a, big.pow(g, q ** j)) if a else 0
                        for g in points)
                    basis_mats.append(psi_row(big, q, vec, n, m, beta, gamma, theta))
            return field, basis_mats, {"regime": "hermitian-row",
                                       "points": points, "trials": trial + 1}
        raise RuntimeError("no Hermitian points found")
    else:
        big = GF(q, n)
        beta, gamma = find_scaled_trace_basis_v2(big, q, n, seed=seed)
        for trial in range(max_trials):
            g = [rng.randrange(big.q) for _ in range(2 * m)]
            moments = symplectic_moments(big, q, g, m)
            if any(moments[t] != 0 for t in range(1, ell)):
                continue
            if not independent_over_prime(big, g):
                continue
            basis_mats = []
            for j in range(ell):
                for a in [q ** i for i in range(n)]:
                    vec = tuple(big.mul(a, big.pow(gk, q ** j)) for gk in g)
                    basis_mats.append(psi_col(big, q, vec, n, m, beta, gamma))
            return field, basis_mats, {"regime": "symplectic-col",
                                       "points": g, "trials": trial + 1,
                                       "moments": moments}
        raise RuntimeError("no symplectic points found")


# ----------------------------------------------------------------------
# CSS sector constructions and censuses.
# ----------------------------------------------------------------------

def sector_mrd_code(p, n, m, size_exp, points=None):
    """Gabidulin MRD sector code in M_{n x m}(F_p) of size p^size_exp.

    Requires size_exp = max(n,m) * k for some k <= min(n,m); minimum
    rank is min(n,m)-k+1.  points optionally overrides evaluation points
    (in GF(p^m) when n<=m, in GF(p^n) for the transposed construction).
    """
    if n > m:
        field, mats = sector_mrd_code(p, m, n, size_exp, points=points)
        return field, [transpose(A) for A in mats]
    if size_exp % m:
        raise ValueError("size_exp must be a multiple of max(n,m)")
    k = size_exp // m
    if not 0 <= k <= n:
        raise ValueError("k out of range")
    field = GF(p, 1)
    if k == 0:
        return field, [tuple(tuple(0 for _ in range(m)) for _ in range(n))]
    big = GF(p, m)
    if points is None:
        points = [p ** i for i in range(n)]
    code = gabidulin_eval(big, p, points, k)
    # scaled-trace coordinate expansion: coord dot = Tr(gamma u v),
    # so trace orthogonality of sector codes becomes a condition on
    # evaluation points (sum_i sigma^u(g_i) sigma^v(P_i) = 0).
    beta, gamma = find_scaled_trace_basis_v2(big, p, m, seed=0)
    mats = [tuple(tuple(trace_sub_to_prime(
        big, p, m, big.mul(big.mul(gamma, beta[j]), val))
        for j in range(m)) for val in vec) for vec in code]
    return field, mats


def css_pair_search(n, m, d_x, d_z, q=2, seed=0, max_trials=100000):
    """Optimal additive CSS pair at sector distances (d_x, d_z), q prime:
    C_X standard Gabidulin sector, C_Z Gabidulin sector with random
    evaluation points until trace-orthogonal to C_X.  Returns
    (field, cx_mats, cz_mats, trials)."""
    import random
    rng = random.Random(seed)
    exp_x = sector_check_size_exp(n, m, d_z)
    exp_z = sector_check_size_exp(n, m, d_x)
    field, cx = sector_mrd_code(q, n, m, exp_x)
    cx_basis = rref_mats(field, cx)
    # evaluation points live in GF(q^max(n,m)) for the Z sector
    big = GF(q, max(n, m))
    length = min(n, m)
    for trial in range(1, max_trials + 1):
        points = [rng.randrange(big.q) for _ in range(length)]
        if not independent_over_prime(big, points):
            continue
        _, cz = sector_mrd_code(q, n, m, exp_z, points=points)
        cz_basis = rref_mats(field, cz)
        if all(trace_pairing(field, A, B) == 0
               for A in cx_basis for B in cz_basis):
            return field, cx, cz, trial
    raise RuntimeError("no orthogonal CSS sector pair found")


def census_isotropic_f2(n, m):
    """Exhaustive census of F_2-linear isotropic check spaces for small
    (n,m): per check dimension k, count and (K, distance) distribution."""
    ambient = 2 * m * n
    # rank of every label matrix, bits row-major
    field = GF(2, 1)
    ranks = [mat_rank(field, unflatten(
        tuple((v >> i) & 1 for i in range(ambient)), n, 2 * m))
        for v in range(1 << ambient)]

    def pairing(u, v):
        s = 0
        for i in range(n):
            for j in range(m):
                s ^= ((u >> (i * 2 * m + j)) & 1) & ((v >> (i * 2 * m + m + j)) & 1)
                s ^= ((u >> (i * 2 * m + m + j)) & 1) & ((v >> (i * 2 * m + j)) & 1)
        return s

    result = {}
    for k in range(0, m * n + 1):
        total = iso = 0
        dist = {}
        for basis in subspaces_f2(ambient, k):
            total += 1
            if any(pairing(a, b) for a in basis for b in basis):
                continue
            iso += 1
            check_set = set(span_f2(basis))
            constraints = [[pairing(1 << j, b) for j in range(ambient)]
                           for b in basis]
            dual_basis = [sum(bit << j for j, bit in enumerate(vec))
                          for vec in _nullspace_basis(field, constraints, ambient)]
            dual = span_f2(dual_basis)
            diff = [v for v in dual if v not in check_set]
            d = min((ranks[v] for v in diff), default=None)
            key = (2 ** (m * n - k), d)
            dist[key] = dist.get(key, 0) + 1
        result[k] = {"subspaces": total, "isotropic": iso, "dist": dist}
    return result


def census_sector_mrd_f2(n, m, dim):
    """Count dim-dimensional subspaces of M_{n x m}(F_2) that are MRD
    (minimum rank = min(n,m) - dim/max(n,m) + 1 when divisible)."""
    ambient = n * m
    field = GF(2, 1)
    ranks = [mat_rank(field, unflatten(
        tuple((v >> i) & 1 for i in range(ambient)), n, m))
        for v in range(1 << ambient)]
    if dim % max(n, m):
        raise ValueError("dim must be a multiple of max(n,m)")
    delta = min(n, m) - dim // max(n, m) + 1
    total = mrd = 0
    examples = []
    for basis in subspaces_f2(ambient, dim):
        total += 1
        ok = True
        for v in span_f2(basis):
            if v and ranks[v] < delta:
                ok = False
                break
        if ok:
            mrd += 1
            if len(examples) < 3:
                examples.append(basis)
    return {"subspaces": total, "mrd": mrd, "delta": delta,
            "examples": examples}


def census_additive_mrd_m2_f4():
    """All additive (F_2-linear) MRD codes in M_2(F_4) of size 16
    (minimum rank 2), split by F_4-linearity.  Encoding: entry (i,j)
    occupies bits 2*(2i+j), 2*(2i+j)+1 (base-2 digits of the F_4 entry)."""
    field4 = GF(2, 2)

    def decode(v):
        return tuple(tuple((v >> (2 * (2 * i + j))) & 3 for j in range(2))
                     for i in range(2))

    ranks = [mat_rank(field4, decode(v)) for v in range(256)]
    omega = 2  # primitive element x of GF(4)

    def scale_omega(v):
        out = 0
        for t in range(4):
            entry = (v >> (2 * t)) & 3
            out |= field4.mul(omega, entry) << (2 * t)
        return out

    total = mrd = mrd_linear = 0
    example_nonlinear = None
    for basis in subspaces_f2(8, 4):
        total += 1
        code = span_f2(basis)
        if any(v and ranks[v] < 2 for v in code):
            continue
        mrd += 1
        code_set = set(code)
        if all(scale_omega(v) in code_set for v in code):
            mrd_linear += 1
        elif example_nonlinear is None:
            example_nonlinear = [decode(v) for v in code]
    return {"subspaces": total, "additive_mrd": mrd,
            "fq_linear": mrd_linear, "nonlinear": mrd - mrd_linear,
            "example_nonlinear": example_nonlinear}


def sector_mrd_list_f2(n, m, dim):
    """List of basis tuples (bit ints) of all MRD subspaces of
    M_{n x m}(F_2) of the given dimension (dim multiple of max(n,m))."""
    ambient = n * m
    field = GF(2, 1)
    ranks = [mat_rank(field, unflatten(
        tuple((v >> i) & 1 for i in range(ambient)), n, m))
        for v in range(1 << ambient)]
    delta = min(n, m) - dim // max(n, m) + 1
    out = []
    for basis in subspaces_f2(ambient, dim):
        if all(ranks[v] >= delta for v in span_f2(basis) if v):
            out.append(basis)
    return out


def css_mrd_pair_census_f2(n, m, dim):
    """Ordered pairs of MRD sector subspaces (dim each) of M_{n x m}(F_2)
    that are trace-orthogonal; these are exactly the optimal CSS sector
    pairs at the corresponding sector distances when K > 1."""
    mrd = sector_mrd_list_f2(n, m, dim)
    pairs = 0
    per_first = []
    for basis_x in mrd:
        count = 0
        for basis_z in mrd:
            if all(bin(a & b).count("1") % 2 == 0
                   for a in basis_x for b in basis_z):
                count += 1
        per_first.append(count)
        pairs += count
    return {"mrd_sectors": len(mrd), "orthogonal_pairs": pairs,
            "per_first_min": min(per_first) if per_first else 0,
            "per_first_max": max(per_first) if per_first else 0}
