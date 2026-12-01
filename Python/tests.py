import math
import random
import sys
import time
import numpy as np
from qiskit.quantum_info import Statevector, state_fidelity, random_statevector
from blochSphere import BlochSphere
from NQubitSystem import NQubitSystem, _mask_to_controls
import doki


# ---------------------------------------
# Validation & Memory Helpers
# ---------------------------------------

def check(condition: bool, message: str) -> None:
    """Enforces test assertions also when Python is executed with -O."""
    if not condition:
        raise AssertionError(message)


def circular_step_diff(step_a: int, step_b: int) -> int:
    """Shortest circular distance between two quantized angular steps."""
    diff = abs(step_a - step_b)
    return min(diff, BlochSphere.STEPS - diff)


def real_python_memory_bytes(obj, seen=None) -> int:
    """Recursively estimates the real RAM footprint (in bytes) of a Python object."""
    if seen is None:
        seen = set()
    obj_id = id(obj)
    if obj_id in seen:
        return 0
    seen.add(obj_id)

    if isinstance(obj, np.ndarray):
        return sys.getsizeof(obj)

    size = sys.getsizeof(obj)
    if isinstance(obj, dict):
        size += sum(
            real_python_memory_bytes(k, seen) + real_python_memory_bytes(v, seen)
            for k, v in obj.items()
        )
    elif isinstance(obj, (tuple, list, set, frozenset)):
        size += sum(real_python_memory_bytes(item, seen) for item in obj)
    elif hasattr(obj, "__slots__"):
        size += sum(
            real_python_memory_bytes(getattr(obj, s), seen)
            for s in obj.__slots__
            if hasattr(obj, s)
        )
    elif hasattr(obj, "__dict__"):
        size += real_python_memory_bytes(obj.__dict__, seen)
    return size


def format_bytes(num_bytes: int) -> str:
    """Formats a byte count"""
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024.0 or unit == "GiB":
            return f"{int(value)} B" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


# ---------------------------------------
# Calculate metrics with NumPy and Qiskit
# ---------------------------------------

def calculate_state_metrics(original_vector, reconstructed_vector) -> dict:
    """
    Calculates state metrics using Qiskit for fidelity and NumPy for
    both raw and phase-aligned linear L2 error, plus norm preservation.
    """
    #Convert the vector to arrays
    orig_arr = np.asarray(original_vector, dtype=np.complex128)
    rec_arr = np.asarray(reconstructed_vector, dtype=np.complex128)

    #Calculate euclidean norms
    norm_orig = float(np.linalg.norm(orig_arr))
    norm_rec = float(np.linalg.norm(rec_arr))
    if norm_orig == 0.0 or norm_rec == 0.0:
        raise ValueError("Vectors must have non-zero norm.")

    #Normalize vectors and apply fix value for the decimal part
    orig_norm = NQubitSystem.fix_value(orig_arr / norm_orig)
    rec_norm = NQubitSystem.fix_value(rec_arr / norm_rec)

    #Calculate fidelity using qiskit
    fidelity = float(min(1.0, state_fidelity(Statevector(orig_norm), Statevector(rec_norm))))

    #Measures euclidean distance between vectors.
    raw_l2_error = float(np.linalg.norm(orig_norm - rec_norm))

    #calculates complex scalar product 
    overlap = np.vdot(orig_norm, rec_norm)
    #difference between global phase
    global_phase_delta = float(np.angle(overlap)) if np.abs(overlap) > 1e-10 else 0.0
    #opposite rotation
    phase_alignment = complex(math.cos(-global_phase_delta), math.sin(-global_phase_delta))

    aligned_errors = orig_norm - (rec_norm * phase_alignment)
    aligned_l2_error = float(np.linalg.norm(aligned_errors))
    max_amp_error = float(np.max(np.abs(aligned_errors)))

    return {
        "norm_original": norm_orig,
        "norm_reconstructed": norm_rec,
        "norm_error": abs(norm_orig - norm_rec),
        "fidelity": fidelity,
        "infidelity": max(0.0, 1.0 - fidelity),
        "raw_l2_error": raw_l2_error,
        "aligned_l2_error": aligned_l2_error,
        "max_aligned_amplitude_error": max_amp_error,
        "global_phase_delta_rad": global_phase_delta,
    }


# ----------------------------------
# Vector Generators (NumPy / Qiskit)
# ----------------------------------

def _get_numpy_rng(random_generator=None) -> np.random.Generator:
    """Returns a NumPy Generator from a seed, random.Random, or existing Generator."""
    if isinstance(random_generator, np.random.Generator):
        return random_generator
    if random_generator is not None and hasattr(random_generator, "randint"):
        return np.random.default_rng(random_generator.randint(0, 2**32 - 1))
    if isinstance(random_generator, int):
        return np.random.default_rng(random_generator)
    return np.random.default_rng()


def generate_separable_state_vector(n_qubits: int, random_generator=None) -> np.ndarray:
    """Generates a Haar-uniform random separable N-qubit state vector."""
    np_rng = _get_numpy_rng(random_generator)
    state = np.array([1.0 + 0j], dtype=np.complex128)
    for _ in range(n_qubits):
        q = np_rng.normal(size=2) + 1j * np_rng.normal(size=2)
        q = NQubitSystem.fix_value(q / np.linalg.norm(q))
        state = np.kron(state, q)
    return NQubitSystem.fix_value(state)


def generate_partial_entanglement_vector(n_qubits: int, random_generator=None) -> np.ndarray:
    """
    Agrupate the qubits in pairs in two maximum entangled states.
    """
    state = np.array([1.0 + 0j], dtype=np.complex128)
    bell_pair = np.array([1 / math.sqrt(2), 0, 0, 1 / math.sqrt(2)], dtype=np.complex128)
    plus_state = np.array([1 / math.sqrt(2), 1 / math.sqrt(2)], dtype=np.complex128)

    for i in range(0, n_qubits, 2):
        if i + 1 < n_qubits:
            state = np.kron(state, bell_pair)
        else:
            state = np.kron(state, plus_state)
    return NQubitSystem.fix_value(state)


def generate_ghz_state_vector(n_qubits: int, random_generator=None) -> np.ndarray:
    """
    Sets as 1/sqrt(2) the first element and the last, leaving the rest at 0.
    """
    dim = 1 << n_qubits
    state = np.zeros(dim, dtype=np.complex128)
    state[0] = 1.0 / math.sqrt(2)
    state[-1] = 1.0 / math.sqrt(2)
    return state


def generate_ghz_blocks_vector(n_qubits: int, block_size: int = 3, random_generator=None) -> np.ndarray:
    """
    Divides the N qubits in groups of 3, each one on GHZ state.
    """
    state = np.array([1.0 + 0j], dtype=np.complex128)
    for start in range(0, n_qubits, block_size):
        current_block_size = min(block_size, n_qubits - start)
        block_dim = 1 << current_block_size
        block_vector = np.zeros(block_dim, dtype=np.complex128)
        block_vector[0] = 1.0 / math.sqrt(2)
        block_vector[-1] = 1.0 / math.sqrt(2)
        state = np.kron(state, block_vector)
    return NQubitSystem.fix_value(state)


def generate_w_state_vector(n_qubits: int, random_generator=None) -> np.ndarray:
    """
    Sets as 1/sqrt(n) in all N states with an only in binary. N(N+1)/2 spheres.
    """
    dim = 1 << n_qubits
    state = np.zeros(dim, dtype=np.complex128)
    indices = 1 << np.arange(n_qubits)
    state[indices] = 1.0 / math.sqrt(n_qubits)
    return state


def generate_dense_random_vector(n_qubits: int, random_generator=None) -> np.ndarray:
    """
    Uses Qiskit to generate a random quantum vector without simmetry
    """
    np_rng = _get_numpy_rng(random_generator)
    seed = int(np_rng.integers(0, 2**32 - 1))
    state = random_statevector(1 << n_qubits, seed=seed).data
    return NQubitSystem.fix_value(state)


# =================
# Sphere Generators
# =================

def generate_random_spheres(n_qubits: int, density: float = 1.0, random_generator=None) -> dict:
    """
    Creates a random sphere dictionary scaled to 32-bit BlochSphere.STEPS,
    keeping accumulated controlled theta angles strictly inside the (0, pi/2) quadrant.
    """
    rng = random_generator if isinstance(random_generator, random.Random) else random.Random(random_generator)
    spheres = {}
    steps = BlochSphere.STEPS
    mask = BlochSphere.MASK
    scale = max(1, steps // 65536)
    budget_steps = 5000 * scale  # Safe angular budget ~0.48 rad around the unitary base

    for i in range(1, n_qubits + 1):
        theta_unitary_steps = rng.randint(7000 * scale, 9000 * scale) << 1
        phi_unitary_steps = rng.randint(1000 * scale, steps - 1000 * scale)
        spheres[(i, frozenset())] = BlochSphere(theta_unitary_steps, phi_unitary_steps)

        if density > 0.0 and i > 1:
            num_ctrl_masks = (1 << (i - 1)) - 1
            if density >= 1.0:
                selected_masks = list(range(1, num_ctrl_masks + 1))
            else:
                selected_masks = [m for m in range(1, num_ctrl_masks + 1) if rng.random() <= density]

            if selected_masks:
                max_positive_spheres = (len(selected_masks) // 2) + 1
                max_steps_per_sphere = budget_steps // max_positive_spheres
                if max_steps_per_sphere < 1:
                    raise ValueError(
                        f"Bit resolution ({BlochSphere.BITS}-bit) is too low for "
                        f"{len(selected_masks)} active controlled spheres on qubit {i}."
                    )
                min_safe_steps = max(1, min(15 * scale, max_steps_per_sphere // 2))

                for idx, m in enumerate(selected_masks):
                    magnitude_steps = rng.randint(min_safe_steps, max_steps_per_sphere)
                    sign = 1 if (idx % 2 == 0) else -1
                    theta_controlled_steps = (sign * magnitude_steps) & mask
                    phi_controlled_steps = rng.randint(1000 * scale, steps - 1000 * scale)
                    new_sphere = BlochSphere(theta_controlled_steps, phi_controlled_steps)
                    if not new_sphere.is_redundant(has_controls=True):
                        spheres[(i, _mask_to_controls(m, i))] = new_sphere
    return spheres


def compare_sphere_dicts(dict1: dict, dict2: dict) -> tuple[bool, int, float]:
    if set(dict1.keys()) != set(dict2.keys()):
        return False, -1, float("inf")
    max_step_error = 0
    for key in dict1:
        s1, s2 = dict1[key], dict2[key]
        error_theta = circular_step_diff(s1.theta_steps, s2.theta_steps)
        error_phi = circular_step_diff(s1.phi_steps, s2.phi_steps)
        max_step_error = max(max_step_error, error_theta, error_phi)
    return True, max_step_error, max_step_error * BlochSphere.DELTA


# ===============================
# Unit Tests & Doki Integration
# ===============================

def test_controlled_phase_only() -> None:
    """Verifies contextual pruning preserves pure controlled-phase gates (CZ: theta=0, phi=pi)."""
    cz_state = np.array([0.5, 0.5, 0.5, -0.5], dtype=np.complex128)
    sys_cz = NQubitSystem.from_state_vector(cz_state)
    ctrl_key = (2, frozenset({1}))
    check(ctrl_key in sys_cz.spheres, "Controlled phase sphere (CZ) was erroneously pruned!")
    check(sys_cz.spheres[ctrl_key].theta_steps == 0, "CZ controlled sphere must have theta_steps == 0.")

    rec_vec = sys_cz.to_state_vector()
    metrics = calculate_state_metrics(cz_state, rec_vec)
    check(abs(metrics["norm_reconstructed"] - 1.0) < 1e-12, f"CZ non-unitary norm: {metrics['norm_reconstructed']}")
    check(metrics["infidelity"] < 1e-12, f"CZ infidelity too high: {metrics['infidelity']}")
    check(metrics["raw_l2_error"] < 1e-8, f"CZ raw L2 error too high: {metrics['raw_l2_error']}")
    print(
        f"Controlled-Z (pure phase) regression test verified "
        f"(F={metrics['fidelity']:.12f}, RawL2={metrics['raw_l2_error']:.2e})"
    )


def test_doki_integration(n_qubits: int = 6, verbose: int = 0) -> None:
    vec = generate_ghz_blocks_vector(n_qubits)
    sys_orig = NQubitSystem.from_state_vector(vec)
    reg = sys_orig.to_doki_registry(verbose=verbose)
    try:
        sys_from_doki = NQubitSystem.from_doki_registry(reg, n_qubits, verbose=verbose)
        same_keys, max_err, _ = compare_sphere_dicts(sys_orig.spheres, sys_from_doki.spheres)
        phase_step_err = circular_step_diff(sys_orig.global_phase_steps, sys_from_doki.global_phase_steps)

        vec_orig = sys_orig.to_state_vector()
        vec_doki = sys_from_doki.to_state_vector()
        metrics = calculate_state_metrics(vec_orig, vec_doki)

        check(same_keys and max_err <= 1, f"Doki sphere mismatch for N={n_qubits}: err={max_err}")
        check(phase_step_err <= 1, f"Doki global phase mismatch for N={n_qubits}: err={phase_step_err}")
        check(abs(metrics["norm_reconstructed"] - 1.0) < 1e-12, f"Doki non-unitary norm: {metrics['norm_reconstructed']}")
        check(metrics["norm_error"] < 1e-12, f"Doki norm error too high: {metrics['norm_error']}")
        check(metrics["infidelity"] < 1e-12, f"Doki infidelity too high: {metrics['infidelity']}")
        check(metrics["raw_l2_error"] < 1e-8, f"Doki raw L2 error too high: {metrics['raw_l2_error']}")
        print(
            f"Native integration with Doki C Registry verified for N = {n_qubits:<2} "
            f"(F={metrics['fidelity']:.12f}, RawL2={metrics['raw_l2_error']:.2e})"
        )
    finally:
        doki.registry_del(reg, verbose)


# =====================================================================
# Performance, precision and memory footprint tests in both directions.
#   Direction 1: (Vector -> Spheres -> Vector)
#   Direction 2: (Spheres -> Vector -> Spheres)
# =====================================================================

def run_performance_tests(n_qubits=8, seed=20261028, run_direction_2=True):
    theo_spheres = (1 << n_qubits) - 1
    doki_p2_bytes = 16 * (1 << n_qubits)  # Doki complex128 (16 B/amplitude)
    c_dense_full_bytes = 2 + ((BlochSphere.BITS + 7) // 8) + theo_spheres * BlochSphere.packed_angle_bytes()

    print("\n" + "=" * 126)
    print(
        f" Direction 1: Vector -> Spheres -> Vector ({n_qubits} Qubits | {BlochSphere.BITS}-Bit | "
        f"Delta={BlochSphere.DELTA:.3e} rad)"
    )
    print(
        f" Full C-Buffer Reference -> Spheres (Dense, no idx): {format_bytes(c_dense_full_bytes)} | "
        f"Doki complex128: {format_bytes(doki_p2_bytes)}"
    )
    print("=" * 126)

    scenarios = [
        ("Separable", generate_separable_state_vector, n_qubits),
        ("Bell", generate_partial_entanglement_vector, n_qubits),
        ("GHZ Global", generate_ghz_state_vector, n_qubits),
        ("Blocks GHZ-3", generate_ghz_blocks_vector, n_qubits),
        ("W State", generate_w_state_vector, n_qubits * (n_qubits + 1) // 2),
        ("Dense Random", generate_dense_random_vector, theo_spheres),
    ]

    for i, (name, gen_func, expected_spheres) in enumerate(scenarios):
        rng = random.Random(seed + n_qubits * 100 + i)
        orig_vec = gen_func(n_qubits, random_generator=rng)

        t0 = time.perf_counter()
        sys1 = NQubitSystem.from_state_vector(orig_vec)
        t_dec1 = time.perf_counter() - t0

        t0 = time.perf_counter()
        rec_vec = sys1.to_state_vector()
        t_enc = time.perf_counter() - t0

        t0 = time.perf_counter()
        sys2 = NQubitSystem.from_state_vector(rec_vec)
        t_dec2 = time.perf_counter() - t0

        total_time = t_dec1 + t_enc + t_dec2
        same_keys, max_step_err, _ = compare_sphere_dicts(sys1.spheres, sys2.spheres)
        phase_step_err = circular_step_diff(sys1.global_phase_steps, sys2.global_phase_steps)
        metrics = calculate_state_metrics(orig_vec, rec_vec)

        c_sparse_bytes = sys1.packed_memory_bytes(include_index=True)
        py_spheres_bytes = real_python_memory_bytes(sys1)
        py_vec_bytes = real_python_memory_bytes(orig_vec)

        # Fixed strict 32-bit validation thresholds
        step_limit = max(1, int(math.sqrt(expected_spheres)))

        check(
            len(sys1.spheres) == expected_spheres,
            f"Incorrect sphere count in {name}: {len(sys1.spheres)} != {expected_spheres}",
        )
        check(
            same_keys and max_step_err <= step_limit,
            f"Step drift exceeded in {name}. Allowed: {step_limit}, Actual: {max_step_err}",
        )
        check(
            phase_step_err <= 1,
            f"Global phase step drift in {name}: {phase_step_err}",
        )
        check(
            abs(metrics["norm_reconstructed"] - 1.0) < 1e-12 and metrics["norm_error"] < 1e-12,
            f"Norm preservation failed in {name}: norm={metrics['norm_reconstructed']}, err={metrics['norm_error']}",
        )
        check(
            metrics["infidelity"] < 1e-12,
            f"Excessive infidelity in {name}: {metrics['infidelity']}",
        )
        check(
            abs(metrics["global_phase_delta_rad"]) < 1e-6 and metrics["raw_l2_error"] < 1e-6,
            f"Vector/phase mismatch in {name}: phase={metrics['global_phase_delta_rad']:.3e}, "
            f"raw_l2={metrics['raw_l2_error']:.3e}",
        )

        print(
            f"[{name:<13}] Sph: {len(sys1.spheres):>7}/{theo_spheres:<7} | "
            f"F: {metrics['fidelity']:.12f} (1-F:{metrics['infidelity']:.2e}) | "
            f"RawL2:{metrics['raw_l2_error']:.2e} | StepErr:{max_step_err:>3} | "
            f"C-Mem: {format_bytes(c_sparse_bytes):>10} | "
            f"PyRAM: {format_bytes(py_spheres_bytes):>10} vs {format_bytes(py_vec_bytes):>10} | "
            f"T:{total_time:.3f}s (D1:{t_dec1:.2f}s E:{t_enc:.2f}s)"
        )

    if run_direction_2:
        print("\n" + "-" * 126)
        print(f" Direction 2: Spheres -> Vector -> Spheres ({n_qubits} Qubits | {BlochSphere.BITS}-Bit)")
        print("-" * 126)

        densities = [
            ("Density 0%", 0.0),
            ("Density 25%", 0.25),
            ("Density 50%", 0.50),
            ("Density 75%", 0.75),
            ("Density 100%", 1.0),
        ]

        for i, (name, density) in enumerate(densities):
            rng = random.Random(seed + n_qubits * 100 + 50 + i)
            orig_spheres = generate_random_spheres(n_qubits, density=density, random_generator=rng)
            sys_orig = NQubitSystem(n_qubits, orig_spheres, global_phase_steps=0)

            t0 = time.perf_counter()
            inter_vec = sys_orig.to_state_vector()
            sys_rec = NQubitSystem.from_state_vector(inter_vec)
            vec_check = sys_rec.to_state_vector()
            total_time = time.perf_counter() - t0

            same_keys, max_step_err, max_ang_err = compare_sphere_dicts(orig_spheres, sys_rec.spheres)
            phase_step_err = circular_step_diff(sys_orig.global_phase_steps, sys_rec.global_phase_steps)
            metrics = calculate_state_metrics(inter_vec, vec_check)

            step_limit = max(2, int(math.sqrt(len(orig_spheres))))

            check(same_keys, f"Topology mismatch in {name} (N={n_qubits})")
            check(max_step_err <= step_limit, f"Step error > {step_limit} in {name}: {max_step_err}")
            check(phase_step_err <= 1, f"Global phase step error in {name}: {phase_step_err}")
            check(
                abs(metrics["norm_reconstructed"] - 1.0) < 1e-12 and metrics["norm_error"] < 1e-12,
                f"Norm preservation failed in {name}: norm={metrics['norm_reconstructed']}",
            )
            check(metrics["infidelity"] < 1e-12, f"Excessive infidelity in {name}: {metrics['infidelity']}")
            check(
                abs(metrics["global_phase_delta_rad"]) < 1e-6 and metrics["raw_l2_error"] < 1e-6,
                f"Vector/phase mismatch in {name}: phase={metrics['global_phase_delta_rad']:.3e}, "
                f"raw_l2={metrics['raw_l2_error']:.3e}",
            )

            print(
                f"[{name:<13}] Sph: {len(orig_spheres):>7}/{theo_spheres:<7} | "
                f"ExactTopo: {'YES' if same_keys else 'NO '} | "
                f"StepErr:{max_step_err:>3} ({max_ang_err:.2e} rad) | "
                f"F: {metrics['fidelity']:.12f} | RawL2:{metrics['raw_l2_error']:.2e} | "
                f"T:{total_time:.3f}s"
            )


if __name__ == "__main__":
    BlochSphere.set_bits(32)

    test_controlled_phase_only()
    for n in (8, 12, 16, 18, 20):
        test_doki_integration(n_qubits=n)

    for n in (8, 12, 16, 18, 20):
        run_performance_tests(n_qubits=n, run_direction_2=True)