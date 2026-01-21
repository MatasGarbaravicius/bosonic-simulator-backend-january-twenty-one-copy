import numpy as np
import pytest
from numpy.testing import assert_allclose

from bosonic_simulator.algorithms.evolution import applyunitaries
from bosonic_simulator.algorithms.overlaps import overlaptriple
from bosonic_simulator.types.gaussian_state_description import GaussianStateDescription
from bosonic_simulator.types.gaussian_unitary_description import (
    BeamSplitterDescription,
    DisplacementDescription,
    PhaseShiftDescription,
    SqueezingDescription,
)
from bosonic_simulator.utils.coherent_state_utils import displacement_vector
from bosonic_simulator.utils.coherent_state_utils import overlap as coherent_overlap
from bosonic_simulator.utils.coherent_state_utils import overlap as utils_overlap

# -----------------------------------------------------------------------------
# Test 1: Coherent State Triangle (Lambda = 0)
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("n_modes", [1, 2, 3])
@pytest.mark.parametrize("iteration", range(5))
def test_overlaptriple_coherent_standard(
    n_modes, iteration, random_coherent_triple_generator
):
    """
    Verifies overlaptriple for coherent states with lambda=0.

    We use the analytic overlap formula (utils_overlap) as the Oracle.
    """
    # 1. Generate 3 Random Coherent States using Fixture
    seed = 4000 * n_modes + iteration
    alpha, beta, gamma, _, _, _ = random_coherent_triple_generator(n_modes, seed)

    # 2. Extract descriptions (Identity covariances, real displacements)
    # Coherent states have Identity covariance.
    identity = np.eye(2 * n_modes)
    d1 = displacement_vector(alpha)
    d2 = displacement_vector(beta)
    d3 = displacement_vector(gamma)

    # 3. Calculate "Given" Overlaps using the Oracle
    # u = <gamma | alpha>
    u_input = utils_overlap(gamma, alpha)

    # v = <alpha | beta>
    v_input = utils_overlap(alpha, beta)

    # 4. Calculate Expected Output using the Oracle
    # expected = <beta | gamma>
    expected = utils_overlap(beta, gamma)

    # 5. Execute algorithm
    result = overlaptriple(
        gamma1=identity,
        gamma2=identity,
        gamma3=identity,
        d1=d1,
        d2=d2,
        d3=d3,
        u=u_input,
        v=v_input,
        lambda_=np.zeros(n_modes, dtype=np.complex128),
    )

    # 6. Assert
    assert_allclose(result, expected, err_msg=f"Failed n={n_modes}, iter={iteration}")


# -----------------------------------------------------------------------------
# Test 2: Displaced Triangle (Lambda != 0)
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("n_modes", [1, 2, 3])
@pytest.mark.parametrize("iteration", range(5))
def test_overlaptriple_with_displacement(
    n_modes, iteration, random_coherent_triple_generator
):
    """
    Verifies overlaptriple with a non-zero displacement parameter lambda.

    Logic:
    u = <gamma | D(lambda) | alpha>
    Since D(lambda)|alpha> = exp(i * Im(alpha . conj(lambda)) |alpha - lambda>,
    we can compute u analytically using utils_overlap.
    """
    seed = 5000 * n_modes + iteration
    rng = np.random.default_rng(seed)

    # 1. Generate States
    alpha, beta, gamma, _, _, _ = random_coherent_triple_generator(n_modes, seed)

    # 2. Generate Random Lambda
    real_lam = rng.uniform(-1.0, 1.0, size=n_modes)
    imag_lam = rng.uniform(-1.0, 1.0, size=n_modes)
    lambda_val = real_lam + 1j * imag_lam

    # 3. Compute Analytic 'u' with displacement
    # Formula: D(L)|a> = exp(i Im(a . L*)) |L - a>
    phase_arg = np.dot(alpha, np.conj(lambda_val))
    phase_factor = np.exp(1j * np.imag(phase_arg))

    displaced_alpha = alpha - lambda_val

    # u = <gamma | (phase * |alpha+lambda>) >
    u_input = phase_factor * utils_overlap(gamma, displaced_alpha)

    # v = <alpha | beta>
    v_input = utils_overlap(alpha, beta)

    # Expected = <beta | gamma>
    expected = utils_overlap(beta, gamma)

    # 4. Inputs for the algorithm
    identity = np.eye(2 * n_modes)
    d1 = displacement_vector(alpha)
    d2 = displacement_vector(beta)
    d3 = displacement_vector(gamma)

    # 5. Execute
    result = overlaptriple(
        gamma1=identity,
        gamma2=identity,
        gamma3=identity,
        d1=d1,
        d2=d2,
        d3=d3,
        u=u_input,
        v=v_input,
        lambda_=lambda_val,
    )

    # 6. Assert
    assert_allclose(result, expected, err_msg=f"Failed n={n_modes}, iter={iteration}")


# -----------------------------------------------------------------------------
# Test 3: General Self-Consistency (Random Unitaries)
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("n_modes", [1, 2, 3])
@pytest.mark.parametrize("iteration", range(15))
def test_overlaptriple_self_consistency_random_states(
    n_modes, iteration, random_gaussian_state_generator
):
    """
    Verifies overlaptriple using randomly generated complex Gaussian states.
    psi1 = psi2 = psi3 = psi
    Expected <psi | psi> = 1.0
    """
    # 1. Generate Random State
    seed = 6000 * n_modes + iteration
    state, debug_log = random_gaussian_state_generator(
        n_modes=n_modes, depth=20, seed=seed
    )

    # 2. Prepare Inputs
    d_vec = displacement_vector(state.amplitude)
    u_input = np.complex128(1.0 + 0j)
    v_input = np.complex128(1.0 + 0j)
    lambda_zero = np.zeros(n_modes, dtype=np.complex128)

    # 3. Execute
    result = overlaptriple(
        gamma1=state.covariance_matrix,
        gamma2=state.covariance_matrix,
        gamma3=state.covariance_matrix,
        d1=d_vec,
        d2=d_vec,
        d3=d_vec,
        u=u_input,
        v=v_input,
        lambda_=lambda_zero,
    )

    # 4. Assert
    assert_allclose(
        result,
        1.0 + 0j,
        atol=1e-5,
        err_msg=f"Failed n={n_modes}, iter={iteration}.\nCircuit:\n{debug_log}\nEnergy:{state.energy()}\nCovariance matrix condition number:{np.linalg.cond(state.covariance_matrix)}",
    )


# n = 2
# gsd = GaussianStateDescription.vacuum_state(n)
# gsd = applyunitaries(
#     gsd,
#     [
#         SqueezingDescription(np.float64(0.5), 1),
#         BeamSplitterDescription(
#             angle=np.float64(1.5708), mode_j_index=1, mode_k_index=0
#         ),
#         # BeamSplitterDescription(
#         #     angle=np.float64(-1.5708), mode_j_index=1, mode_k_index=0
#         # ),
#     ],
# )
# np.set_printoptions(precision=4, suppress=True)
# print(gsd.covariance_matrix)
# print(gsd.amplitude)
# print(gsd.overlap)
# print(
#     overlaptriple(
#         gsd.covariance_matrix,
#         gsd.covariance_matrix,
#         gsd.covariance_matrix,
#         displacement_vector(gsd.amplitude),
#         displacement_vector(gsd.amplitude),
#         displacement_vector(gsd.amplitude),
#         np.complex128(1),
#         np.complex128(1),
#         np.zeros(n, dtype=np.complex128),
#     )
# )  # expected: 1
