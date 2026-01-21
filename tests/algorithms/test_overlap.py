import numpy as np
import pytest
from numpy.testing import assert_allclose

from bosonic_simulator.algorithms.overlaps import overlap
from bosonic_simulator.utils.coherent_state_utils import overlap as utils_overlap

# -----------------------------------------------------------------------------
# Test 1: Comparison with Analytic Formula (Coherent States)
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("n_modes", [1, 2, 3])
@pytest.mark.parametrize("iteration", range(5))
def test_overlap_consistent_with_utils(
    n_modes, iteration, random_coherent_triple_generator
):
    """
    Verifies that the general Gaussian overlap algorithm matches the
    analytic formula for coherent states.
    """
    # 1. Generate Data using the Fixture
    seed = 7000 * n_modes + iteration
    # Unpack the first two states, ignore gamma
    alpha, beta, _, desc1, desc2, _ = random_coherent_triple_generator(
        n_modes, seed=seed
    )

    # 2. Compute using General Algorithm (System Under Test)
    # The algorithm works on the GaussianStateDescription
    result_algo = overlap(desc1, desc2)

    # 3. Compute using Analytic Formula (Oracle)
    # The utility works on the raw complex amplitudes
    result_utils = utils_overlap(alpha, beta)

    # 4. Assert
    assert_allclose(
        result_algo, result_utils, err_msg=f"Mismatch for n={n_modes}, iter={iteration}"
    )


# -----------------------------------------------------------------------------
# Test 2: Self-Overlap Normalization (Random States)
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("n_modes", [1, 2, 3])
@pytest.mark.parametrize("iteration", range(15))
def test_overlap_normalization_random_states(
    n_modes, iteration, random_gaussian_state_generator
):
    """
    Verifies that <psi | psi> = 1.0 for randomly generated Gaussian states.
    """
    # 1. Generate Random State
    seed = 8000 * n_modes + iteration
    state, debug_log = random_gaussian_state_generator(
        n_modes=n_modes, depth=20, seed=seed
    )

    # 2. Compute Overlap
    result = overlap(state, state)

    # 3. Assert
    assert_allclose(
        result,
        1.0 + 0j,
        atol=1e-5,
        err_msg=f"Normalization failed for n={n_modes}.\nCircuit:\n{debug_log}",
    )
