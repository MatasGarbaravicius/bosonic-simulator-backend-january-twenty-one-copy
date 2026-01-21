import numpy as np
import pytest
from bosonic_simulator.utils.block_diagonal_symplectic_form_utils import (
    multiply_vector,
    add_multiple_inplace_to,
)

MULTIPLY_VECTOR_TEST_CASES = [
    (
        "real_n=2",
        # fmt: off
        np.array([1.0, 2.0, 3.0, 4.0]),
        # fmt: on
        # fmt: off
        np.array([2.0, -1.0, 4.0, -3.0])
        # fmt: on
    ),
    (
        "complex_n=2",
        # fmt: off
        np.array([1.0 + 1j, 2.0 + 2j, 3.0 + 3j, 4.0 + 4j]),
        # fmt: on
        # fmt: off
        np.array([2.0 + 2j, -1.0 - 1j, 4.0 + 4j, -3.0 - 3j])
        # fmt: on
    ),
    (
        "real_n=3",
        # fmt: off
        np.array([1., 2., 3., 4., 5., 6.]),
        # fmt: on
        # fmt: off
        np.array([2., -1., 4., -3., 6., -5.])
        # fmt: on
    ),
    (
        "complex_n=3",
        # fmt: off
        np.array([
            0.0 + 1j, 0.0 + 2j, 
            0.0 + 3j, 0.0 + 4j, 
            0.0 + 5j, 0.0 + 6j
        ]),
        # fmt: on
        # fmt: off
        np.array([
            0.0 + 2j, 0.0 - 1j, 
            0.0 + 4j, 0.0 - 3j, 
            0.0 + 6j, 0.0 - 5j
        ])
        # fmt: on
    ),
]


@pytest.mark.parametrize("test_name, vector, expected", MULTIPLY_VECTOR_TEST_CASES)
def test_multiply_vector(test_name, vector, expected):
    """
    Verifies that multiply_vector computes Omega * vector correctly.
    """
    result = multiply_vector(vector)

    np.testing.assert_equal(result, expected, err_msg=f"Failed test case: {test_name}")


ADD_MULTIPLE_INPLACE_TO_TEST_CASES = [
    (
        "real_n=1",
        # fmt: off
        np.array([
            [1.0, 2.0],
            [3.0, 4.0]
        ]),
        # fmt: on
        np.float64(5.0),
        # fmt: off
        np.array([
            [1.0, 7.0],
            [-2.0, 4.0]
        ])
        # fmt: on
    ),
    (
        "complex_n=1",
        # fmt: off
        np.array([
            [1.0 + 1j, 2.0 + 2j],
            [3.0 + 3j, 4.0 + 4j]
        ]),
        # fmt: on
        np.complex128(2.0 - 2.0j),
        # fmt: off
        np.array([
            [1.0 + 1j, 4.0 + 0j],
            [1.0 + 5j, 4.0 + 4j]
        ])
        # fmt: on
    ),
    (
        "complex_n=2",
        # fmt: off
        np.array([
            [1.+0j,  2.+1j,  3.+2j,  4.+3j],
            [5.+4j,  6.+5j,  7.+6j,  8.+7j],
            [9.+8j, 10.+9j, 11.+10j, 12.+11j],
            [13.+12j, 14.+13j, 15.+14j, 16.+15j],
        ]),
        # fmt: on
        np.complex128(1.0 + 2.0j),
        # fmt: off
        np.array([
            [1.+0j,  3.+3j,  3.+2j,  4.+3j],
            [4.+2j,  6.+5j,  7.+6j,  8.+7j],
            [9.+8j, 10.+9j, 11.+10j, 13.+13j],
            [13.+12j, 14.+13j, 14.+12j, 16.+15j],
        ])
        # fmt: on
    ),
    (
        "real_n=3",
        # fmt: off
        np.array([
            [1.,  2.,  3.,  4.,  5.,  6.],
            [7.,  8.,  9., 10., 11., 12.],
            [13., 14., 15., 16., 17., 18.],
            [19., 20., 21., 22., 23., 24.],
            [25., 26., 27., 28., 29., 30.],
            [31., 32., 33., 34., 35., 36.],
        ]),
        # fmt: on
        np.float64(0.5),
        # fmt: off
        np.array([
            [1.,  2.5,  3.,  4.,  5.,  6.],
            [6.5, 8.,  9., 10., 11., 12.],
            [13., 14., 15., 16.5, 17., 18.],
            [19., 20., 20.5, 22., 23., 24.],
            [25., 26., 27., 28., 29., 30.5],
            [31., 32., 33., 34., 34.5, 36.],
        ])
        # fmt: on
    ),
]


@pytest.mark.parametrize(
    "test_name, matrix, scalar, expected", ADD_MULTIPLE_INPLACE_TO_TEST_CASES
)
def test_add_multiple_inplace_to(test_name, matrix, scalar, expected):
    """
    Verifies that add_multiple_inplace_to correctly updates the matrix,
    by adding scalar * Omega, for small sizes (n=1, 2, 3).
    """
    add_multiple_inplace_to(matrix, scalar)

    np.testing.assert_equal(matrix, expected, err_msg=f"Failed test case: {test_name}")
