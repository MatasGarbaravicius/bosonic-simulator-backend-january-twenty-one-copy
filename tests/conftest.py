import pytest
import numpy as np
from typing import Callable, Tuple, List

from bosonic_simulator.types.gaussian_state_description import GaussianStateDescription
from bosonic_simulator.types.gaussian_unitary_description import (
    GaussianUnitaryDescription,
)
from bosonic_simulator.types.gaussian_unitary_description import (
    SqueezingDescription,
    DisplacementDescription,
    PhaseShiftDescription,
    BeamSplitterDescription,
)
from bosonic_simulator.algorithms.evolution import applyunitaries

# Type definitions
RandomStateFactory = Callable[[int, int, int], Tuple[GaussianStateDescription, str]]
RandomCoherentTripleFactory = Callable[
    [int, int],
    Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,  # alpha, beta, gamma vectors
        GaussianStateDescription,
        GaussianStateDescription,
        GaussianStateDescription,  # Descriptions
    ],
]
RandomVectorFactory = Callable[[int, int], np.ndarray]
# Generator for a LIST of operators
RandomOpListFactory = Callable[
    [int, int, List[str], int], List[GaussianUnitaryDescription]
]


@pytest.fixture
def random_gaussian_state_generator() -> RandomStateFactory:
    """
    Fixture returning a factory function.
    Generates a random Gaussian state via a random circuit.

    Returns:
        Function(n_modes, depth, seed) -> (state_description, debug_log_string)
    """

    def _generate(
        n_modes: int, depth: int = 20, seed: int = 42
    ) -> Tuple[GaussianStateDescription, str]:
        rng = np.random.default_rng(seed)
        state = GaussianStateDescription.vacuum_state(n_modes)

        # Log operations for debugging failures
        debug_log = [f"Initial State: Vacuum(n={n_modes})"]

        for step in range(depth):
            # 1. Safety Check: Prevent Numerical Instability
            if np.linalg.cond(state.covariance_matrix) > 1e10:
                debug_log.append(
                    "--- Aborting generation early: Covariance matrix condition number limit reached (Stability Safety) ---"
                )
                break

            # 2. Randomly select an operation
            # 0: Squeezing, 1: Displacement, 2: PhaseShift, 3: BeamSplitter (if n>=2)
            choices = [0, 1, 2]
            if n_modes >= 2:
                choices.append(3)

            op_type = rng.choice(choices)
            op = None
            log_entry = ""

            if op_type == 0:  # Squeezing S(z)
                # Limit z per step to avoid exploding energy too fast
                z = np.float64(rng.uniform(0.1, 0.6))
                idx = int(rng.integers(0, n_modes))
                op = SqueezingDescription(parameter=z, mode_index=idx)
                log_entry = f"Squeezing(mode={idx}, z={z:.4f})"

            elif op_type == 1:  # Displacement D(alpha)
                # real = rng.uniform(-1.0, 1.0, size=n_modes)
                # imag = rng.uniform(-1.0, 1.0, size=n_modes)
                real = np.complex128(rng.integers(-1, 1, size=n_modes))
                imag = np.complex128(rng.integers(-1, 1, size=n_modes))
                alpha = np.array(real + 1j * imag, dtype=np.complex128)
                op = DisplacementDescription(amplitude=alpha)
                log_entry = f"Displacement(alpha_norm={np.linalg.norm(alpha):.2f})"

            elif op_type == 2:  # PhaseShift R(phi)
                phi = np.float64(rng.uniform(0, 2 * np.pi))
                idx = int(rng.integers(0, n_modes))
                op = PhaseShiftDescription(angle=phi, mode_index=idx)
                log_entry = f"PhaseShift(mode={idx}, phi={phi:.4f})"

            elif op_type == 3:  # BeamSplitter B(theta)
                theta = np.float64(rng.uniform(0, 2 * np.pi))
                idxs = rng.choice(n_modes, size=2, replace=False)
                op = BeamSplitterDescription(
                    angle=theta, mode_j_index=int(idxs[0]), mode_k_index=int(idxs[1])
                )
                log_entry = f"BeamSplitter(modes={idxs}, theta={theta:.4f})"

            # 3. Apply the operation
            if op:
                state = applyunitaries(state, [op])
                debug_log.append(f"Step {step+1}: {log_entry}")

        return state, "\n".join(debug_log)

    return _generate


@pytest.fixture
def random_coherent_triple_generator() -> RandomCoherentTripleFactory:
    """
    Fixture returning a factory function.
    Generates THREE random coherent states (alpha, beta, gamma).

    Useful for 'triangle' tests where we need 3 states.
    Returns:
        (alpha, beta, gamma, desc_alpha, desc_beta, desc_gamma)
    """

    def _generate(n_modes: int, seed: int = 42):
        rng = np.random.default_rng(seed)

        def _make_state():
            real = rng.uniform(-1.0, 1.0, size=n_modes)
            imag = rng.uniform(-1.0, 1.0, size=n_modes)
            amp = np.array(real + 1j * imag, dtype=np.complex128)
            desc = GaussianStateDescription.coherent_state(amp)
            return amp, desc

        alpha, d_alpha = _make_state()
        beta, d_beta = _make_state()
        gamma, d_gamma = _make_state()

        return alpha, beta, gamma, d_alpha, d_beta, d_gamma

    return _generate


@pytest.fixture
def random_complex_vector_generator() -> RandomVectorFactory:
    """
    Generates a random complex vector of dimension n.
    """

    def _generate(n: int, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        real = rng.uniform(-2.0, 2.0, size=n)
        imag = rng.uniform(-2.0, 2.0, size=n)
        return np.array(real + 1j * imag, dtype=np.complex128)

    return _generate


@pytest.fixture
def random_unitary_list_generator() -> RandomOpListFactory:
    """
    Generates a list of random GaussianUnitaryDescriptions.

    Parameters:
        n_modes: Number of modes in the system.
        length: How many operators to generate.
        allowed_types: List of strings ['squeezing', 'displacement', 'phase', 'beamsplitter']
        seed: Random seed.
    """

    def _generate(
        n_modes: int, length: int, allowed_types: List[str], seed: int = 42
    ) -> List[GaussianUnitaryDescription]:
        rng = np.random.default_rng(seed)
        ops = []

        # Filter allowed types based on n_modes (cannot do BS if n=1)
        valid_types = [
            t for t in allowed_types if not (t == "beamsplitter" and n_modes < 2)
        ]

        for _ in range(length):
            op_type = rng.choice(valid_types)

            if op_type == "displacement":
                # real = rng.uniform(-1.0, 1.0, size=n_modes)
                # imag = rng.uniform(-1.0, 1.0, size=n_modes)
                real = np.complex128(rng.integers(-1, 1, size=n_modes))
                imag = np.complex128(rng.integers(-1, 1, size=n_modes))
                amp = np.array(real + 1j * imag, dtype=np.complex128)
                ops.append(DisplacementDescription(amplitude=amp))

            elif op_type == "phase":
                phi = np.float64(rng.uniform(0, 2 * np.pi))
                idx = int(rng.integers(0, n_modes))
                ops.append(PhaseShiftDescription(angle=phi, mode_index=idx))

            elif op_type == "beamsplitter":
                theta = np.float64(rng.uniform(0, 2 * np.pi))
                idxs = rng.choice(n_modes, size=2, replace=False)
                ops.append(
                    BeamSplitterDescription(
                        angle=theta,
                        mode_j_index=int(idxs[0]),
                        mode_k_index=int(idxs[1]),
                    )
                )

            elif op_type == "squeezing":
                z = np.float64(rng.uniform(0.1, 0.5))
                idx = int(rng.integers(0, n_modes))
                ops.append(SqueezingDescription(parameter=z, mode_index=idx))

        return ops

    return _generate


# from bosonic_simulator.algorithms.evolution import applyunitary

# gsd = GaussianStateDescription.vacuum_state(3)
# gamma = np.array([-1, 0, -1], dtype=np.complex128)
# gsd = applyunitaries(gsd, [DisplacementDescription(-gamma)])
# print(f"gsd.amplitude = {gsd.amplitude}")
# print()

# beta = np.array([-1 - 1j, 0, 0], dtype=np.complex128)
# print(f"beta = {beta}")
# temp_gsd = applyunitary(gsd, DisplacementDescription(beta))
# print(f"gamma-beta = {gamma-beta}")
# print(f"temp_gsd.amplitude = {temp_gsd.amplitude}")
# print(f"temp_gsd.overlap = {temp_gsd.overlap}")
# print()

# print(f"beta = {beta}")
# final_gsd = applyunitary(temp_gsd, DisplacementDescription(-beta))
# print(f"final_gsd.amplitude = {final_gsd.amplitude}")
# print(f"final_gsd.overlap = {final_gsd.overlap}")
# print(f"gsd.amplitude = {gsd.amplitude}")
