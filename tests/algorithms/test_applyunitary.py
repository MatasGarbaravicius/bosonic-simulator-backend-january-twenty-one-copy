import numpy as np
import pytest
from numpy.testing import assert_allclose

from bosonic_simulator.algorithms.evolution import applyunitaries
from bosonic_simulator.types.gaussian_state_description import GaussianStateDescription
from bosonic_simulator.types.gaussian_unitary_description import (
    SqueezingDescription,
    DisplacementDescription,
    PhaseShiftDescription,
    BeamSplitterDescription,
)

# -----------------------------------------------------------------------------
# UNIT TESTS: Verification against Paper Equations
# These tests use fixed scenarios to verify specific formulas.
# -----------------------------------------------------------------------------


import numpy as np
import pytest
from numpy.testing import assert_allclose

from bosonic_simulator.algorithms.evolution import applyunitaries
from bosonic_simulator.types.gaussian_state_description import GaussianStateDescription
from bosonic_simulator.types.gaussian_unitary_description import (
    DisplacementDescription,
    SqueezingDescription,
    BeamSplitterDescription,
    PhaseShiftDescription,
)

# =============================================================================
# EXPLICIT TEST DATA CONSTANTS
# =============================================================================

# fmt: off
# Initial Diagonal Gamma (8x8 for N=4)
# Diag(1, 2, 3, 4, 5, 6, 7, 8)
GAMMA_DIAG = np.diag(np.arange(1, 9, dtype=np.float64))

# Initial Correlated Gamma (8x8 for N=4)
# Symmetric with off-diagonal correlations between mode 0 and 1
GAMMA_CORR = np.array([
    [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 2.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.5, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.0]
], dtype=np.float64)

# Initial Amplitudes
ALPHA_1 = np.array([1.+1.j, 2.+0.j, 0.-1.j, 1.-1.j], dtype=np.complex128)
ALPHA_2 = np.array([2.+0.j, 0.+2.j, 1.+1.j, 0.+0.j], dtype=np.complex128)

# Initial Overlaps
R_1 = np.complex128(1.0 + 0.0j)
R_2 = np.complex128(0.8 + 0.6j) # Magnitude 1.0, phase rotated
# fmt: on

# =============================================================================
# 1. DISPLACEMENT TEST CASES
# =============================================================================

DISPLACEMENT_TEST_CASES = [
    {
        "name": "Displacement_N=4_Integer",
        "input_state": GaussianStateDescription(
            np.eye(8, dtype=np.float64), ALPHA_1, R_1
        ),
        "operation": DisplacementDescription(
            np.array([1.0 + 0j, 1.0 + 0j, 0.0 + 0j, 0.0 + 0j], dtype=np.complex128)
        ),
        # Eq 19 variant: alpha' = alpha - beta (or similar, checking basic subtraction)
        # fmt: off
        "expected_alpha": np.array([
            0. + 1.j,  # (1+1j) - (1)
            1. + 0.j,  # (2+0j) - (1)
            0. - 1.j,  # Unchanged
            1. - 1.j   # Unchanged
        ], dtype=np.complex128),
        # fmt: on
        "expected_gamma": np.eye(8, dtype=np.float64),
        "S_matrix": np.eye(8, dtype=np.float64),
        "expected_overlap": np.exp(1j),
        # Derivation:
        # Based on Eq 19: Global phase update is r' = r * exp(i * Im(alpha^T * beta)).
        # alpha=[1+1j, 2, ...], beta=[1, 1, 0, 0].
        # Dot product alpha*beta = (1+1j)*1 + 2*1 = 3 + 1j.
        # Im(3 + 1j) = 1.0. Given r_in=1.0, r_out = exp(1j).
    },
]

# =============================================================================
# 2. SQUEEZING TEST CASES
# =============================================================================
# S(z=0.5) on Mode 0
_z = np.float64(0.5)
_ez = np.exp(_z)
_enz = np.exp(-_z)

# fmt: off
S_SQUEEZE_MODE0 = np.array([
    [_enz, 0., 0., 0., 0., 0., 0., 0.],
    [0.,  _ez, 0., 0., 0., 0., 0., 0.],
    [0.,   0., 1., 0., 0., 0., 0., 0.],
    [0.,   0., 0., 1., 0., 0., 0., 0.],
    [0.,   0., 0., 0., 1., 0., 0., 0.],
    [0.,   0., 0., 0., 0., 1., 0., 0.],
    [0.,   0., 0., 0., 0., 0., 1., 0.],
    [0.,   0., 0., 0., 0., 0., 0., 1.]
], dtype=np.float64)
# fmt: on

# Expected Overlap Factor for Identity Gamma: 1/sqrt(cosh(z))
_squeeze_overlap_factor = 1.0 / np.sqrt(np.cosh(_z))

SQUEEZING_TEST_CASES = [
    {
        "name": "Squeezing_Diagonal_Gamma",
        # Input has diagonal noise (Thermal state)
        "input_state": GaussianStateDescription(GAMMA_DIAG, ALPHA_1, R_1),
        "operation": SqueezingDescription(parameter=_z, mode_index=0),
        "S_matrix": S_SQUEEZE_MODE0,
        "check_overlap_change": True,
    },
    {
        "name": "Squeezing_Correlated_Gamma",
        "input_state": GaussianStateDescription(GAMMA_CORR, ALPHA_2, R_2),
        "operation": SqueezingDescription(parameter=_z, mode_index=0),
        "S_matrix": S_SQUEEZE_MODE0,
        "check_overlap_change": True,
    },
    {
        "name": "Squeezing_Identity_Gamma_Overlap_Check",
        "input_state": GaussianStateDescription(
            np.eye(8, dtype=np.float64), ALPHA_1, R_1
        ),
        "operation": SqueezingDescription(parameter=_z, mode_index=0),
        "S_matrix": S_SQUEEZE_MODE0,
        "expected_overlap": np.complex128(R_1 * _squeeze_overlap_factor),
    },
]

# =============================================================================
# 3. BEAMSPLITTER TEST CASES
# =============================================================================

# --- Case 1: Modes (2,3) -> Indices 1,2. Angle pi/3 ---
_ang1 = np.float64(np.pi / 3)
_c1, _s1 = np.cos(_ang1), np.sin(_ang1)

# fmt: off
S_BS_12_PI3 = np.array([
    [1., 0.,   0.,   0.,   0.,   0., 0., 0.],
    [0., 1.,   0.,   0.,   0.,   0., 0., 0.],
    [0., 0.,  _c1,   0.,   0.,  _s1, 0., 0.], 
    [0., 0.,   0.,  _c1, -_s1,   0., 0., 0.], 
    [0., 0.,   0.,  _s1,  _c1,   0., 0., 0.], 
    [0., 0., -_s1,   0.,   0.,  _c1, 0., 0.], 
    [0., 0.,   0.,   0.,   0.,   0., 1., 0.],
    [0., 0.,   0.,   0.,   0.,   0., 0., 1.]
], dtype=np.float64)
# fmt: on

# --- Case 2: Modes (3,2) -> Indices 2,1. Angle pi/6 ---
# j=2 (indices 4,5), k=1 (indices 2,3)
_ang2 = np.float64(np.pi / 6)
_c2, _s2 = np.cos(_ang2), np.sin(_ang2)

# fmt: off
S_BS_21_PI6 = np.array([
    [1., 0.,   0.,   0.,   0.,   0., 0., 0.],
    [0., 1.,   0.,   0.,   0.,   0., 0., 0.],
    [0., 0.,  _c2,   0.,   0.,  _s2, 0., 0.],
    [0., 0.,   0.,  _c2, -_s2,   0., 0., 0.],
    [0., 0.,   0.,  _s2,  _c2,   0., 0., 0.],
    [0., 0., -_s2,   0.,   0.,  _c2, 0., 0.],
    [0., 0.,   0.,   0.,   0.,   0., 1., 0.],
    [0., 0.,   0.,   0.,   0.,   0., 0., 1.]
], dtype=np.float64)
# fmt: on

# --- Case 3: Modes (1,4) -> Indices 0,3. Angle pi/2 ---
_ang3 = np.float64(np.pi / 2)
_c3, _s3 = np.cos(_ang3), np.sin(_ang3)  # c=0, s=1

# fmt: off
S_BS_03_PI2 = np.array([
    [_c3,   0., 0., 0., 0., 0.,   0.,  _s3], 
    [  0., _c3, 0., 0., 0., 0., -_s3,   0.], 
    [  0.,  0., 1., 0., 0., 0.,   0.,   0.],
    [  0.,  0., 0., 1., 0., 0.,   0.,   0.],
    [  0.,  0., 0., 0., 1., 0.,   0.,   0.],
    [  0.,  0., 0., 0., 0., 1.,   0.,   0.],
    [  0., _s3, 0., 0., 0., 0.,  _c3,   0.], 
    [-_s3,  0., 0., 0., 0., 0.,   0.,  _c3]  
], dtype=np.float64)
# fmt: on

BEAMSPLITTER_TEST_CASES = [
    {
        "name": "BS_Modes12_Diagonal",
        "input_state": GaussianStateDescription(GAMMA_DIAG, ALPHA_1, R_1),
        "operation": BeamSplitterDescription(
            angle=_ang1, mode_j_index=1, mode_k_index=2
        ),
        "S_matrix": S_BS_12_PI3,
        "expected_overlap": R_1,
    },
    {
        "name": "BS_Modes21_Correlated",
        "input_state": GaussianStateDescription(GAMMA_CORR, ALPHA_2, R_2),
        "operation": BeamSplitterDescription(
            angle=_ang2, mode_j_index=2, mode_k_index=1
        ),
        "S_matrix": S_BS_21_PI6,
        "expected_overlap": R_2,
    },
    {
        "name": "BS_Modes03_Diagonal_PiHalf",
        "input_state": GaussianStateDescription(GAMMA_DIAG, ALPHA_1, R_1),
        "operation": BeamSplitterDescription(
            angle=_ang3, mode_j_index=0, mode_k_index=3
        ),
        "S_matrix": S_BS_03_PI2,
        "expected_overlap": R_1,
    },
]

# =============================================================================
# 4. PHASE SHIFT TEST CASES
# =============================================================================
_phi1 = np.float64(np.pi / 3)
_cp1, _sp1 = np.cos(_phi1), np.sin(_phi1)
_phi2 = np.float64(np.pi / 2)
_cp2, _sp2 = np.cos(_phi2), np.sin(_phi2)

# fmt: off
S_PHASE_MODE1 = np.array([
    [1.,   0.,    0.,   0., 0., 0., 0., 0.],
    [0.,   1.,    0.,   0., 0., 0., 0., 0.],
    [0.,   0.,  _cp1, _sp1, 0., 0., 0., 0.],
    [0.,   0., -_sp1, _cp1, 0., 0., 0., 0.],
    [0.,   0.,    0.,   0., 1., 0., 0., 0.],
    [0.,   0.,    0.,   0., 0., 1., 0., 0.],
    [0.,   0.,    0.,   0., 0., 0., 1., 0.],
    [0.,   0.,    0.,   0., 0., 0., 0., 1.]
], dtype=np.float64)

S_PHASE_MODE2 = np.array([
    [1., 0., 0., 0.,    0.,    0., 0., 0.],
    [0., 1., 0., 0.,    0.,    0., 0., 0.],
    [0., 0., 1., 0.,    0.,    0., 0., 0.],
    [0., 0., 0., 1.,    0.,    0., 0., 0.],
    [0., 0., 0., 0.,  _cp2,  _sp2, 0., 0.],
    [0., 0., 0., 0., -_sp2,  _cp2, 0., 0.],
    [0., 0., 0., 0.,    0.,    0., 1., 0.],
    [0., 0., 0., 0.,    0.,    0., 0., 1.]
], dtype=np.float64)
# fmt: on

PHASE_TEST_CASES = [
    {
        "name": "Phase_Mode1_Diagonal",
        "input_state": GaussianStateDescription(GAMMA_DIAG, ALPHA_1, R_1),
        "operation": PhaseShiftDescription(angle=_phi1, mode_index=1),
        "S_matrix": S_PHASE_MODE1,
        "expected_overlap": R_1,
    },
    {
        "name": "Phase_Mode2_Correlated",
        "input_state": GaussianStateDescription(GAMMA_CORR, ALPHA_2, R_2),
        "operation": PhaseShiftDescription(angle=_phi2, mode_index=2),
        "S_matrix": S_PHASE_MODE2,
        "expected_overlap": R_2,
    },
]

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def _complex_to_quadrature(alpha: np.ndarray) -> np.ndarray:
    """
    Converts complex amplitudes [a1, a2...] to real quadrature vector [q1, p1, q2, p2...].
    """
    n = len(alpha)
    res = np.zeros(2 * n, dtype=np.float64)
    res[0::2] = np.real(alpha)
    res[1::2] = np.imag(alpha)
    return res


def _quadrature_to_complex(vec: np.ndarray) -> np.ndarray:
    """
    Converts real quadrature vector [q1, p1, q2, p2...] back to complex amplitudes.
    """
    return vec[0::2] + 1j * vec[1::2]


# =============================================================================
# TEST RUNNERS
# =============================================================================


@pytest.mark.parametrize("case_data", DISPLACEMENT_TEST_CASES, ids=lambda d: d["name"])
def test_applyunitary_displacement(case_data):
    """
    Specific runner for Displacement operations.
    Verifies:
    1. Gamma is invariant (and matches explicit expectation).
    2. Alpha subtracts/adds correctly (matches explicit expectation).
    3. Overlap magnitude is preserved.
    """
    # 1. Execute
    result = applyunitaries(case_data["input_state"], [case_data["operation"]])

    # 2. Assert Gamma (Explicit Expectation)
    assert_allclose(
        result.covariance_matrix,
        case_data["expected_gamma"],
        atol=1e-10,
        err_msg=f"{case_data['name']}: Gamma mismatch with expected",
    )

    # 3. Assert Gamma (Symplectic Consistency: S @ G @ S.T)
    # For displacement, S is Identity.
    s_matrix = case_data["S_matrix"]
    recalc_gamma = s_matrix @ case_data["input_state"].covariance_matrix @ s_matrix.T
    assert_allclose(
        result.covariance_matrix,
        recalc_gamma,
        atol=1e-10,
        err_msg=f"{case_data['name']}: Gamma failed S@G@S.T check",
    )

    # 4. Assert Alpha (Explicit Expectation)
    assert_allclose(
        result.amplitude,
        case_data["expected_alpha"],
        atol=1e-10,
        err_msg=f"{case_data['name']}: Alpha mismatch with expected",
    )

    # 5. Assert Overlap Magnitude
    # Displacement preserves the magnitude of the scalar overlap |r|
    expected_overlap = case_data["expected_overlap"]
    assert_allclose(
        result.overlap,
        expected_overlap,
        atol=1e-10,
        err_msg=f"{case_data['name']}: Overlap magnitude mismatch",
    )


@pytest.mark.parametrize(
    "case_data",
    SQUEEZING_TEST_CASES + BEAMSPLITTER_TEST_CASES + PHASE_TEST_CASES,
    ids=lambda d: d["name"],
)
def test_applyunitary_symplectic(case_data):
    """
    General runner for Symplectic operations (Squeezing, BS, Phase).
    Verifies:
    1. Gamma updates via S @ G @ S.T.
    2. Alpha updates via S @ d (converted to/from quadratures).
    3. Overlap updates as expected (either explicitly or strictly changes).
    """
    input_state = case_data["input_state"]
    op = case_data["operation"]
    s_matrix = case_data["S_matrix"]

    # 1. Execute
    result = applyunitaries(input_state, [op])

    # 2. Verify Gamma = S @ G_in @ S.T
    expected_gamma = s_matrix @ input_state.covariance_matrix @ s_matrix.T
    assert_allclose(
        result.covariance_matrix,
        expected_gamma,
        atol=1e-10,
        err_msg=f"{case_data['name']}: Gamma failed S@G@S.T check",
    )

    # 3. Verify Alpha = S @ d_in
    d_in = _complex_to_quadrature(input_state.amplitude)
    d_out_expected = s_matrix @ d_in
    alpha_out_expected = _quadrature_to_complex(d_out_expected)

    assert_allclose(
        result.amplitude,
        alpha_out_expected,
        atol=1e-10,
        err_msg=f"{case_data['name']}: Alpha failed S@d check",
    )

    # 4. Verify Overlap
    if "expected_overlap" in case_data:
        # Strict check against analytic value
        assert_allclose(
            result.overlap,
            case_data["expected_overlap"],
            atol=1e-10,
            err_msg=f"{case_data['name']}: Overlap mismatch",
        )
    elif case_data.get("check_overlap_change", True):
        # Check that overlap HAS changed (e.g. Squeezing on thermal state)
        # Note: We check that it is NOT close to the original
        assert not np.allclose(
            result.overlap, input_state.overlap, atol=1e-10
        ), f"{case_data['name']}: Overlap should have changed but didn't"


# -----------------------------------------------------------------------------
# PROPERTY TESTS: Invariants and robustness
# These use parametrization for easy configuration.
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("n_modes", [2, 3])  # Requires >=2 for BS checks
@pytest.mark.parametrize("op_type", ["displacement", "phase", "beamsplitter"])
@pytest.mark.parametrize("iteration", range(15))
def test_reversibility_of_operations(
    n_modes,
    op_type,
    iteration,
    random_gaussian_state_generator,
    random_unitary_list_generator,
):
    """
    Verifies that U(-theta) * U(theta) * State == State.
    Tests Displacement, PhaseShift, and BeamSplitter with random parameters.
    """
    seed = 200 * n_modes + iteration
    state, _ = random_gaussian_state_generator(n_modes=n_modes, depth=5, seed=seed)

    # Generate 1 random operator of the specific type
    ops = random_unitary_list_generator(
        n_modes, length=1, allowed_types=[op_type], seed=seed + 1
    )
    op_forward = ops[0]

    # Construct the Inverse Operator
    op_inverse = None
    if isinstance(op_forward, DisplacementDescription):
        op_inverse = DisplacementDescription(amplitude=-op_forward.amplitude)
    elif isinstance(op_forward, PhaseShiftDescription):
        op_inverse = PhaseShiftDescription(
            angle=-op_forward.angle, mode_index=op_forward.mode_index
        )
    elif isinstance(op_forward, BeamSplitterDescription):
        op_inverse = BeamSplitterDescription(
            angle=-op_forward.angle,
            mode_j_index=op_forward.mode_j_index,
            mode_k_index=op_forward.mode_k_index,
        )
    else:
        raise TypeError

    # Apply Forward then Inverse
    temp_state = applyunitaries(state, [op_forward])
    final_state = applyunitaries(temp_state, [op_inverse])

    # Assert we returned to the initial state
    assert_allclose(final_state.covariance_matrix, state.covariance_matrix, atol=1e-10)
    assert_allclose(final_state.amplitude, state.amplitude, atol=1e-10)
    assert_allclose(final_state.overlap, state.overlap, atol=1e-10)


@pytest.mark.parametrize("iteration", range(20))
def test_commutation_of_disjoint_modes(
    iteration, random_gaussian_state_generator, random_unitary_list_generator
):
    """
    Verifies that operators acting on completely different modes commute.
    apply(U_A, U_B) == apply(U_B, U_A)
    """
    n_modes = 4  # Use 4 modes to allow two disjoint 2-mode operations (e.g. 2 BSs)
    seed = 300 + iteration
    state, _ = random_gaussian_state_generator(n_modes=n_modes, depth=5, seed=seed)

    # Define disjoint sets of modes: Set A {0, 1}, Set B {2, 3}
    # We generate random ops and manually check if they land in these sets to ensure disjointness.
    # To simplify, we manually create disjoint random ops using the generator's logic helpers
    # or just use the generator and filter.

    # Let's use the generator to make a pool, then pick valid disjoint ones.
    pool = random_unitary_list_generator(
        n_modes,
        length=40,
        allowed_types=["squeezing", "displacement", "phase", "beamsplitter"],
        seed=seed + 1,
    )

    op_a = None
    op_b = None

    # Find an operator acting ONLY on modes 0, 1
    for op in pool:
        indices = []
        if hasattr(op, "mode_index"):
            indices = [op.mode_index]
        elif hasattr(op, "mode_j_index"):
            indices = [op.mode_j_index, op.mode_k_index]
        else:
            continue

        if all(idx in [0, 1] for idx in indices):
            op_a = op
            break

    # Find an operator acting ONLY on modes 2, 3
    for op in pool:
        indices = []
        if hasattr(op, "mode_index"):
            indices = [op.mode_index]
        elif hasattr(op, "mode_j_index"):
            indices = [op.mode_j_index, op.mode_k_index]
        else:
            continue

        if all(idx in [2, 3] for idx in indices):
            op_b = op
            break

    if op_a is None or op_b is None:
        pytest.skip("Could not find suitable disjoint operators in random pool")

    # Apply in order A then B
    state_ab = applyunitaries(applyunitaries(state, [op_a]), [op_b])

    # Apply in order B then A
    state_ba = applyunitaries(applyunitaries(state, [op_b]), [op_a])

    assert_allclose(state_ab.covariance_matrix, state_ba.covariance_matrix, atol=1e-10)
    assert_allclose(
        state_ab.amplitude,
        state_ba.amplitude,
        atol=1e-10,
        err_msg=f"op_a = {op_a}\nop_b = {op_b}",
    )
    assert_allclose(state_ab.overlap, state_ba.overlap, atol=1e-10)


@pytest.mark.parametrize("n_modes", [1, 2])
@pytest.mark.parametrize("iteration", range(5))
def test_global_phase_independence(
    n_modes, iteration, random_gaussian_state_generator, random_unitary_list_generator
):
    """
    Verifies that rotating the scalar 'overlap' r doesn't change how the covariance matrix and
    amplitude evolve under a SEQUENCE of random operators.
    """
    seed = 400 * n_modes + iteration
    state, _ = random_gaussian_state_generator(n_modes=n_modes, depth=5, seed=seed)

    # Create a state copy with rotated overlap (multiply r by i)
    state_rotated = GaussianStateDescription(
        state.covariance_matrix, state.amplitude, state.overlap * 1j
    )

    # Generate a random sequence of operators (active and passive)
    ops = random_unitary_list_generator(
        n_modes,
        length=5,
        allowed_types=["squeezing", "displacement", "phase", "beamsplitter"],
        seed=seed + 1,
    )

    out_1 = applyunitaries(state, ops)
    out_2 = applyunitaries(state_rotated, ops)

    # Covariance evolution should be identical
    assert_allclose(out_1.covariance_matrix, out_2.covariance_matrix, atol=1e-10)
    # Amplitudes should be identical
    assert_allclose(out_1.amplitude, out_2.amplitude, atol=1e-10)
    # The final overlaps should still differ by the same factor i (modulus preserved)
    assert_allclose(np.abs(out_1.overlap), np.abs(out_2.overlap), atol=1e-10)


@pytest.mark.parametrize("n_modes", [2, 3])
@pytest.mark.parametrize("iteration", range(5))
def test_variance_invariance(
    n_modes, iteration, random_gaussian_state_generator, random_unitary_list_generator
):
    """
    Verifies that a SEQUENCE of unitaries (BS, Phase, Displacement)
    preserves Tr(Gamma).
    Strictly excludes Squeezing.
    """
    seed = 500 * n_modes + iteration
    state, _ = random_gaussian_state_generator(n_modes=n_modes, depth=5, seed=seed)

    # Generate sequence of GAMMA-PRESERVING operations (Phase, BS, Displacement)
    # Note: Displacement changes state energy but preserves Covariance Matrix trace.
    ops = random_unitary_list_generator(
        n_modes,
        length=10,
        allowed_types=["phase", "beamsplitter", "displacement"],
        seed=seed + 1,
    )

    new_state = applyunitaries(state, ops)

    tr_in = np.trace(state.covariance_matrix)
    tr_out = np.trace(new_state.covariance_matrix)

    assert_allclose(tr_in, tr_out, atol=1e-10)
