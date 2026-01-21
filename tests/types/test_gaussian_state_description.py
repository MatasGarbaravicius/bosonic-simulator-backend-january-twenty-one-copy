import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from bosonic_simulator.types.gaussian_state_description import (
    GaussianStateDescription,
)

# -----------------------------------------------------------------------------
# Tests for energy()
# -----------------------------------------------------------------------------

ENERGY_TEST_CASES = [
    (
        "n=1_vacuum",
        # Vacuum: Gamma=I (tr=2), alpha=0, n=1
        # E = 0.5*2 + 0 + 1 = 2
        GaussianStateDescription.vacuum_state(1),
        2.0,
    ),
    (
        "n=2_coherent",
        # Coherent |1, i>: Gamma=I (tr=4), alpha=[1, i], n=2
        # |alpha|^2 = 1^2 + |i|^2 = 1 + 1 = 2
        # E = 0.5*4 + 2*2 + 2 = 2 + 4 + 2 = 8
        GaussianStateDescription.coherent_state(np.array([1.0, 1.0j])),
        8.0,
    ),
    (
        "n=1_squeezed_explicit",
        # Manually constructed squeezed state description
        # Gamma = diag(0.5, 2.0), alpha = 0, n = 1
        # tr(Gamma) = 2.5
        # E = 0.5*2.5 + 0 + 1 = 1.25 + 1 = 2.25
        GaussianStateDescription(
            covariance_matrix=np.diag([0.5, 2.0]),
            amplitude=np.zeros(1, dtype=np.complex128),
            overlap=np.complex128(1.0 + 0j),
        ),
        2.25,
    ),
]


@pytest.mark.parametrize("test_name, desc, expected_energy", ENERGY_TEST_CASES)
def test_energy_calculation(test_name, desc, expected_energy):
    """
    Verifies the energy formula: E = 0.5*tr(Gamma) + d^T d + n
    (d^T d = 2 * ||alpha||^2)
    """
    energy = desc.energy()

    assert_allclose(
        energy, expected_energy, err_msg=f"{test_name}: Energy calculation incorrect"
    )
