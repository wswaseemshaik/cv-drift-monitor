import numpy as np

from cvdrift.stats import centroid, chi_square, cosine, mean_std, percent_change


def test_mean_std_empty():
    assert mean_std([]) == (0.0, 0.0)


def test_mean_std_basic():
    m, s = mean_std([1.0, 2.0, 3.0])
    assert abs(m - 2.0) < 1e-9
    assert abs(s - np.std([1, 2, 3])) < 1e-9


def test_cosine_identical():
    v = np.array([1.0, 2.0, 3.0])
    assert abs(cosine(v, v) - 1.0) < 1e-9


def test_cosine_orthogonal():
    assert abs(cosine([1, 0], [0, 1])) < 1e-9


def test_centroid():
    c = centroid([[1, 2], [3, 4], [5, 6]])
    assert list(c) == [3.0, 4.0]


def test_chi_square_identical_zero():
    p = np.array([0.5, 0.5])
    assert chi_square(p, p) < 1e-9


def test_chi_square_disjoint_positive():
    p = np.array([1.0, 0.0])
    q = np.array([0.0, 1.0])
    assert chi_square(p, q) > 0.5


def test_percent_change():
    assert percent_change(10, 12) == 0.2
    assert percent_change(0, 5) == 0.0  # guard divide-by-zero
