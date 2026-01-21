import numpy as np
import pytest
from numpy.testing import assert_allclose
from bosonic_simulator.utils.coherent_state_utils import (
    displacement_vector,
    displacement_vec_to_amplitude,
)
from bosonic_simulator.utils.coherent_state_utils import (
    overlap as utils_overlap,
)
from bosonic_simulator.algorithms.overlaps import (
    overlap as algo_overlap,
)
from bosonic_simulator.types.gaussian_state_description import GaussianStateDescription

DISPLACEMENT_VECTOR_TEST_CASES = [
    (
        "n=1",
        # fmt: off
        np.array([1.0 + 2.0j]),
        # fmt: on
        # fmt: off
        np.array([1.41421356, 2.82842712])
        # fmt: on
    ),
    (
        "n=2",
        # fmt: off
        np.array([
            1.0 + 0.0j, 
            0.0 + 1.0j
        ]),
        # fmt: on
        # fmt: off
        np.array([1.41421356, 0.0, 0.0, 1.41421356])
        # fmt: on
    ),
    (
        "n=3",
        # fmt: off
        np.array([
            0.5 + 0.5j, 
            -0.5 + 0.5j, 
            -0.5 - 0.5j
        ]),
        # fmt: on
        # fmt: off
        np.array([
            0.70710678, 0.70710678,
            -0.70710678, 0.70710678,
            -0.70710678, -0.70710678
        ])
        # fmt: on
    ),
]


@pytest.mark.parametrize(
    "test_name, amplitude, expected", DISPLACEMENT_VECTOR_TEST_CASES
)
def test_displacement_vector(test_name, amplitude, expected):
    """
    Verifies the conversion from amplitude to real displacement vector.
    """
    result = displacement_vector(amplitude)

    assert_allclose(result, expected, err_msg=f"Failed test case: {test_name}")


def generate_overlap_test_cases():
    """
    Generates random test cases for n = 1, 2, 3 modes.
    Returns a list of tuples: (test_id, amplitude1, amplitude2)
    """
    rng = np.random.default_rng(seed=42)

    cases = []

    for n in [1, 2, 3]:
        for i in range(5):
            real1 = rng.uniform(-2.0, 2.0, size=n)
            imag1 = rng.uniform(-2.0, 2.0, size=n)
            alpha1 = real1 + 1j * imag1

            real2 = rng.uniform(-2.0, 2.0, size=n)
            imag2 = rng.uniform(-2.0, 2.0, size=n)
            alpha2 = real2 + 1j * imag2

            case_id = f"n={n}_random_{i+1}"
            cases.append((case_id, alpha1, alpha2))

    return cases


# Generate the list once when the module loads
OVERLAP_TEST_CASES = generate_overlap_test_cases()


@pytest.mark.parametrize("test_id, amplitude1, amplitude2", OVERLAP_TEST_CASES)
def test_overlap_consistency_with_algorithm(test_id, amplitude1, amplitude2):
    """
    Verifies that the utility function overlap(...) produces the same result
    as the function from bosonic_simulator.algorithms.overlaps.
    """
    result_utils = utils_overlap(amplitude1, amplitude2)

    desc1 = GaussianStateDescription.coherent_state(amplitude1)
    desc2 = GaussianStateDescription.coherent_state(amplitude2)

    result_algo = algo_overlap(desc1, desc2)

    assert_allclose(result_utils, result_algo, err_msg=f"Mismatch in case {test_id}")


DISPLACEMENT_VEC_TO_AMPLITUDE_TEST_CASES = [
    (
        "n=1",
        # fmt: off
        np.array([1.41421356, 1.41421356]), # [sqrt(2), sqrt(2)]
        # fmt: on
        # Re = 1.414/sqrt(2) = 1, Im = 1.414/sqrt(2) = 1
        # fmt: off
        np.array([1.0 + 1.0j])
        # fmt: on
    ),
    (
        "n=2",
        # fmt: off
        np.array([
            0.0, 1.41421356,  # Mode 1: 0, sqrt(2)
            1.41421356, 0.0   # Mode 2: sqrt(2), 0
        ]),
        # fmt: on
        # Mode 1: 0 + 1j
        # Mode 2: 1 + 0j
        # fmt: off
        np.array([0.0 + 1.0j, 1.0 + 0.0j])
        # fmt: on
    ),
    (
        "n=3",
        # fmt: off
        np.array([
            -1.41421356, -1.41421356, # Mode 1: -sqrt(2), -sqrt(2)
             1.41421356, -1.41421356, # Mode 2:  sqrt(2), -sqrt(2)
             2.82842712,  0.0         # Mode 3: 2*sqrt(2), 0
        ]),
        # fmt: on
        # Mode 1: -1 - 1j
        # Mode 2:  1 - 1j
        # Mode 3:  2 + 0j
        # fmt: off
        np.array([
            -1.0 - 1.0j, 
             1.0 - 1.0j, 
             2.0 + 0.0j
        ])
        # fmt: on
    ),
]


@pytest.mark.parametrize(
    "test_name, displacement_vec, expected_amplitude",
    DISPLACEMENT_VEC_TO_AMPLITUDE_TEST_CASES,
)
def test_displacement_vec_to_amplitude(test_name, displacement_vec, expected_amplitude):
    """
    Verifies the conversion from real displacement vector back to amplitude.
    """
    result = displacement_vec_to_amplitude(displacement_vec)

    assert_allclose(
        result, expected_amplitude, err_msg=f"Failed test case: {test_name}"
    )
