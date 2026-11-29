"""Uji invariant matematika Soal 2A: python soal2/code/test_models.py."""
import unittest
from fractions import Fraction

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from data import DEGREES, T_TEST, T_TRAIN, Z_TRAIN
from models import (fit_linear_spline, fit_natural_cubic_spline, fit_poly,
                    gauss_pivot_solve, horner)


def exact_coefficients(degree):
    """Oracle rasional: eliminasi Gauss-Jordan, berbeda dari solver produksi."""
    indices = [(18 * j + degree) // (2 * degree) for j in range(degree + 1)]
    x = [Fraction(2 * i, 9) - 1 for i in indices]
    augmented = [[point ** k for k in range(degree + 1)]
                 + [Fraction(str(Z_TRAIN[i]))] for i, point in zip(indices, x)]
    for k in range(degree + 1):
        pivot = next(i for i in range(k, degree + 1) if augmented[i][k])
        augmented[k], augmented[pivot] = augmented[pivot], augmented[k]
        divisor = augmented[k][k]
        augmented[k] = [v / divisor for v in augmented[k]]
        for i in range(degree + 1):
            if i != k:
                multiplier = augmented[i][k]
                augmented[i] = [a - multiplier * b for a, b in zip(augmented[i], augmented[k])]
    return [row[-1] for row in augmented]


class InterpolationTests(unittest.TestCase):
    def test_gauss_requires_pivot_and_preserves_inputs(self):
        A = np.array([[0., 2., 1.], [1., -2., -3.], [2., 3., 1.]])
        expected = np.array([1., -2., 3.])
        b = A @ expected
        original_A, original_b = A.copy(), b.copy()
        assert_allclose(gauss_pivot_solve(A, b), expected)
        assert_array_equal(A, original_A)
        assert_array_equal(b, original_b)
        assert_allclose(gauss_pivot_solve([[1e-100]], [2e-100]), [2.])

    def test_gauss_singular_and_invalid(self):
        for A, b in [([[1, 2], [2, 4]], [1, 2]), ([[0]], [1]),
                     ([[1, 2]], [1]), ([[1]], [1, 2]), ([[np.nan]], [1])]:
            with self.subTest(A=A), self.assertRaises(ValueError):
                gauss_pivot_solve(A, b)

    def test_horner_scalar_multidimensional_and_empty(self):
        x = np.array([[-1., 0.], [1., 2.]])
        assert_allclose(horner([2., -3., 4.], x), 2. - 3. * x + 4. * x * x)
        self.assertIsInstance(horner([2., -3., 4.], 0.5), float)
        self.assertEqual(horner([2.], 100.), 2.)
        self.assertEqual(horner([1., 2.], np.empty((0, 2))).shape, (0, 2))

    def test_all_polynomials_against_exact_rational_oracle(self):
        for degree in DEGREES:
            with self.subTest(degree=degree):
                model = fit_poly(T_TRAIN, Z_TRAIN, degree)
                exact = exact_coefficients(degree)
                assert_allclose(model.coef, [float(c) for c in exact], rtol=2e-11, atol=2e-11)
                indices = [(18 * j + degree) // (2 * degree) for j in range(degree + 1)]
                assert_allclose(model.eval(T_TRAIN[indices]), Z_TRAIN[indices], rtol=0, atol=2e-12)
                expected = []
                for t in T_TEST:
                    x = 2 * Fraction(str(t)) / 9 - 1
                    expected.append(float(sum(c * x ** k for k, c in enumerate(exact))))
                assert_allclose(model.eval(T_TEST), expected, rtol=2e-11, atol=2e-12)
        # d=2 wajib mengambil indeks tengah 5; round(4.5) akan keliru menjadi 4.
        assert_allclose(fit_poly(T_TRAIN, Z_TRAIN, 2).eval(5.), Z_TRAIN[5], atol=1e-14)

    def test_polynomial_recovers_manufactured_coefficients(self):
        x = 2. * T_TRAIN / 9. - 1.
        for degree in DEGREES:
            coefficients = np.arange(degree + 1, dtype=float) / 10.
            data = sum(c * x ** k for k, c in enumerate(coefficients))
            assert_allclose(fit_poly(T_TRAIN, data, degree).coef, coefficients, atol=2e-12)

    def test_linear_segments_and_affine_reproduction(self):
        t = np.array([0., .3, 2., 4.])
        grid = np.linspace(0., 4., 41).reshape(1, 41)
        model = fit_linear_spline(t, 2. + 3. * t)
        assert_allclose(model.eval(grid), 2. + 3. * grid)
        assert_allclose(model.coef[:, 1], 3.)
        data_model = fit_linear_spline(T_TRAIN, Z_TRAIN)
        assert_allclose(data_model.eval(T_TRAIN), Z_TRAIN, atol=1e-15)
        assert_allclose(data_model.eval([.5, 8.5]),
                        [(Z_TRAIN[0] + Z_TRAIN[1]) / 2, (Z_TRAIN[8] + Z_TRAIN[9]) / 2])

    def test_cubic_known_exact_solution(self):
        model = fit_natural_cubic_spline([0., 1., 2.], [3., -2., 1.])
        assert_allclose(model.coef, [[3., -7., 0., 2.], [-2., -1., 6., -2.]])
        assert_allclose(model.eval([.5, 1.5]), [-.25, -1.25])

    def test_cubic_interpolation_c2_and_natural_boundaries(self):
        for t, z in [(T_TRAIN, Z_TRAIN),
                     (np.array([-.5, .2, 1.8, 4., 8.]), np.array([2., -1., 4., .5, 3.]))]:
            model = fit_natural_cubic_spline(t, z)
            h = t[1:] - t[:-1]
            a, b, c, d = model.coef.T
            assert_allclose(model.eval(t), z, atol=2e-15)
            assert_allclose(a + b*h + c*h*h + d*h*h*h, z[1:], atol=2e-15)
            assert_allclose(b[:-1] + 2*c[:-1]*h[:-1] + 3*d[:-1]*h[:-1]**2,
                            b[1:], atol=2e-14)
            assert_allclose(2*c[:-1] + 6*d[:-1]*h[:-1], 2*c[1:], atol=2e-14)
            assert_allclose([2*c[0], 2*c[-1] + 6*d[-1]*h[-1]], [0., 0.], atol=2e-14)

    def test_two_point_splines_scalar_array_and_input_copy(self):
        for fit in [fit_linear_spline, fit_natural_cubic_spline]:
            t, z = np.array([1., 3.]), np.array([2., 8.])
            model = fit(t, z)
            t[:] = 100.
            z[:] = 200.
            self.assertIsInstance(model.eval(2.), float)
            self.assertEqual(model.eval(2.), 5.)
            assert_allclose(model.eval([[1., 2., 3.]]), [[2., 5., 8.]])
            self.assertEqual(model.eval(np.empty((2, 0))).shape, (2, 0))
            for point in [0., 4., np.nan, np.inf]:
                with self.assertRaises(ValueError):
                    model.eval(point)

    def test_training_data_and_degree_validation(self):
        for fit in [fit_linear_spline, fit_natural_cubic_spline]:
            for t, z in [([0], [1]), ([0, 0], [1, 2]), ([1, 0], [1, 2]),
                         ([0, 1], [1]), ([0, np.inf], [1, 2]), ([[0, 1]], [[1, 2]])]:
                with self.assertRaises(ValueError):
                    fit(t, z)
        for degree in [1, 10, 2.5, True]:
            with self.assertRaises(ValueError):
                fit_poly(T_TRAIN, Z_TRAIN, degree)
        with self.assertRaises(ValueError):
            fit_poly(T_TRAIN[:-1], Z_TRAIN[:-1], 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
