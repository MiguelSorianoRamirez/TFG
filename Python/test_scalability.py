"""
-------------------
test_scalability.py
-------------------
Scalability, precision and physical RAM limit tests for NQubitSystem.
    - Mathematical equivalence (10q + 10q -> 20q) Against full state vector.
    - Non-contiguous Bell-pair benchmark (10 different 20q blocks).
    - RAM storage stress test (20% Bell + 80% Separable up to 50M qubits).
    - GHZ global entanglement limit: largest global GHZ block fitting in RAM (20% GHZ + 80% Separable)
"""

import gc
import math
import random
import statistics
import sys
import time
import numpy as np
from blochSphere import BlochSphere
from NQubitSystem import NQubitSystem
from tests import (
    check,
    calculate_state_metrics,
    compare_sphere_dicts,
    format_bytes,
    real_python_memory_bytes,
    generate_separable_state_vector,
    generate_ghz_state_vector,
)


# ------------------
# Auxiliar functions
# ------------------

def format_classic_vector_tib(n_qubits: int) -> str:
    """
    Returns the theoretical size in TiB of a dense complex128 state vector (16 * 2^N bytes).
    Uses base10 logarithms for N > 60 to avoid OverflowError.
    """
    if n_qubits <= 60:
        tib = (16 * (1 << n_qubits)) / (1024 ** 4)
        return f"{tib:.2e} TiB"
    log10_tib = (n_qubits - 36) * math.log10(2.0)
    exp = int(math.floor(log10_tib))
    mantissa = 10.0 ** (log10_tib - exp)
    return f"{mantissa:.2f}e+{exp} TiB"


def format_duration(seconds: float) -> str:
    """Formats time in seconds into the most readable time unit"""
    if seconds < 60:
        return f"{seconds:.2f} s"
    if seconds < 3600:
        return f"{seconds / 60:.2f} min"
    if seconds < 86400:
        return f"{seconds / 3600:.2f} hours"
    return f"{seconds / 86400:.2f} days"


def fast_system_ram_bytes(sys_obj: NQubitSystem) -> int:
    """
    Estimates the static Python RAM footprint of an NQubitSystem by summing
    its dictionary, tuples, frozensets, and each BlochSphere instance.
    """
    spheres = sys_obj.spheres
    size = sys.getsizeof(sys_obj) + sys.getsizeof(spheres)
    empty_fs_counted = False

    for (target, controls), sphere in spheres.items():
        size += sys.getsizeof((target, controls))
        size += sys.getsizeof(target)
        if controls:
            size += sys.getsizeof(controls)
            for c in controls:
                size += sys.getsizeof(c)
        elif not empty_fs_counted:
            # The empty frozenset() counts only once.
            size += sys.getsizeof(controls)
            empty_fs_counted = True

        size += sys.getsizeof(sphere)
        size += sys.getsizeof(sphere.theta_steps)
        size += sys.getsizeof(sphere.phi_steps)
    return size


def validate_ghz_vector_low_ram(rec_vec: np.ndarray) -> dict:
    """
    Validates a reconstructed GHZ vector (norm, fidelity, and aligned L2 error)
    without allocating a 2^N reference vector. It computes the full vector norm
    and checks only the first and last amplitudes, since all intermediate
    amplitudes in |GHZ> are zero (any leakage reduces the normalized endpoints).
    """
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    norm_rec = float(np.linalg.norm(rec_vec)) #Euclidean norm
    if norm_rec == 0.0:
        raise ValueError("Reconstructed GHZ vector has zero norm.")

    a0 = rec_vec[0] / norm_rec
    a1 = rec_vec[-1] / norm_rec
    overlap = inv_sqrt2 * (a0 + a1)
    fidelity = float(min(1.0, abs(overlap) ** 2))

    aligned_l2 = math.sqrt(max(0.0, 2.0 - 2.0 * min(1.0, abs(overlap))))

    return {
        "norm_reconstructed": norm_rec,
        "fidelity": fidelity,
        "infidelity": max(0.0, 1.0 - fidelity),
        "aligned_l2_error": aligned_l2,
    }


# -----------------------------------------------------
# State Generators (20% Entangled + 80% Haar Separable)
# -----------------------------------------------------

def generate_20pct_bell_vector(n_qubits: int, random_generator=None) -> np.ndarray:
    """
    Generates an n-qubit state vector with 20% of qubits in contiguous Bell pairs
    (|00> + |11>)/sqrt(2) and the remaining 80% as Haar-random separable qubits.
    """
    n_entangled = (int(round(n_qubits * 0.20)) // 2) * 2
    n_sep = n_qubits - n_entangled

    state = np.array([1.0 + 0j], dtype=np.complex128)
    bell = np.array([1.0 / math.sqrt(2), 0.0, 0.0, 1.0 / math.sqrt(2)], dtype=np.complex128)
    for _ in range(n_entangled // 2):
        state = np.kron(state, bell)
    if n_sep > 0:
        sep = generate_separable_state_vector(n_sep, random_generator=random_generator)
        state = np.kron(state, sep)
    return NQubitSystem.fix_value(state)


def generate_noncontiguous_20pct_bell_block(n_qubits: int = 20, random_generator=None) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """
    Generates an n-qubit state vector with 20% qubits in Bell pairs place at random
    non-contiguous positions, and the remaining ones a independent Haar-random separable qubits.
    Returns the state_vector (np.ndarray of 2^n_qubits) and bell_pairs_1based (sorted list of (q_a, q_b) qubit index pairs)
    """

    rng = random_generator if isinstance(random_generator, random.Random) else random.Random(random_generator)
    n_pairs = max(1, int(round(n_qubits * 0.20)) // 2)
    n_entangled = 2 * n_pairs
    n_sep = n_qubits - n_entangled

    # Shuffle positions to place entangled pairs non-contiguously
    all_positions = list(range(n_qubits))
    rng.shuffle(all_positions)
    entangled_pos = all_positions[:n_entangled]
    sep_pos = all_positions[n_entangled:]

    bell_pairs_1based = sorted(
        tuple(sorted((entangled_pos[2 * k] + 1, entangled_pos[2 * k + 1] + 1)))
        for k in range(n_pairs)
    )

    # Build bell state and separable qubits
    state = np.array([1.0 + 0j], dtype=np.complex128)
    bell = np.array([1.0 / math.sqrt(2), 0.0, 0.0, 1.0 / math.sqrt(2)], dtype=np.complex128)
    for _ in range(n_pairs):
        state = np.kron(state, bell)
    if n_sep > 0:
        sep = generate_separable_state_vector(n_sep, random_generator=rng)
        state = np.kron(state, sep)

    # Reorder the qubits into their assigned random positions
    phys_for_logical = entangled_pos + sep_pos
    axes = [0] * n_qubits
    for logical_idx, phys_idx in enumerate(phys_for_logical):
        axes[phys_idx] = logical_idx

    permuted_state = state.reshape([2] * n_qubits).transpose(axes).reshape(-1)
    return NQubitSystem.fix_value(permuted_state), bell_pairs_1based


def generate_20pct_ghz_vector(n_qubits: int, random_generator=None) -> np.ndarray:
    """
    Generates an n-qubit state vector where 20% of qubits form a single global GHZ state
    (|0..0> + |1..1>)/sqrt(2) and the remaining 80% are Haar-random separable qubits.
    """
    n_entangled = max(2, int(round(n_qubits * 0.20)))
    n_sep = n_qubits - n_entangled

    ghz = generate_ghz_state_vector(n_entangled)
    if n_sep > 0:
        sep = generate_separable_state_vector(n_sep, random_generator=random_generator)
        state = np.kron(ghz, sep)
    else:
        state = ghz
    return NQubitSystem.fix_value(state)


# -------------------------------------------------
# Tensor Composition, Extraction & Blind Union-Find
# -------------------------------------------------

def compose_systems(systems: list[NQubitSystem]) -> NQubitSystem:
    """
    Joins independent NQubitSystem instances into a single NQubitSystem without
    multiplying huge state vectors, by applying the tensor product directly in
    sphere space (shifting qubit indices).
    Can only be used for blocks with no entanglement between them.
    """
    merged_spheres = {}
    total_qubits = 0
    total_global_phase = 0

    for sys_block in systems:
        offset = total_qubits
        for (target, controls), sphere in sys_block.spheres.items():
            shifted = frozenset(c + offset for c in controls) if controls else frozenset()
            merged_spheres[(target + offset, shifted)] = sphere
        total_qubits += sys_block.n_qubits
        total_global_phase = (total_global_phase + sys_block.global_phase_steps) & BlochSphere.MASK

    return NQubitSystem(total_qubits, merged_spheres, global_phase_steps=total_global_phase)


def extract_block(full_system: NQubitSystem, start_qubit: int, block_size: int) -> NQubitSystem:
    """
    Extracts an independent subsystem from the global structure for vector reconstruction
    and validation.
    """
    end_qubit = start_qubit + block_size - 1
    offset = start_qubit - 1
    local_spheres = {}

    for (target, controls), sphere in full_system.spheres.items():
        if start_qubit <= target <= end_qubit:
            if any(c < start_qubit or c > end_qubit for c in controls):
                raise ValueError(f"Block [{start_qubit}, {end_qubit}] has external entanglement.")
            local_spheres[(target - offset, frozenset(c - offset for c in controls))] = sphere

    return NQubitSystem(block_size, local_spheres, global_phase_steps=0)


def extract_blocks_single_pass(full_system: NQubitSystem, block_indices: set[int], block_size: int) -> dict[int, NQubitSystem]:
    """
    Extracts multiple sampled blocks in a single pass over the spheres dictionary,
    avoiding repeated full scans over 50M spheres during validation.
    """
    buckets = {b_idx: {} for b_idx in block_indices}
    for (target, controls), sphere in full_system.spheres.items():
        b_idx = (target - 1) // block_size
        if b_idx in buckets:
            start_q = b_idx * block_size + 1
            end_q = start_q + block_size - 1
            offset = start_q - 1
            if any(c < start_q or c > end_q for c in controls):
                raise ValueError(f"Block {b_idx} has external entanglement.")
            buckets[b_idx][(target - offset, frozenset(c - offset for c in controls))] = sphere

    return {
        b_idx: NQubitSystem(block_size, local_sph, global_phase_steps=0)
        for b_idx, local_sph in buckets.items()
    }


def discover_independent_subsystems(full_system: NQubitSystem) -> list[tuple[list[int], NQubitSystem]]:
    """
    Discovers all independent subsystems by inspecting the control dependency graph of full_system.spheres.
    """
    parent = list(range(full_system.n_qubits + 1))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for target, controls in full_system.spheres.keys():
        for c in controls:
            union(target, c)

    comp_qubits = {}
    for q in range(1, full_system.n_qubits + 1):
        comp_qubits.setdefault(find(q), []).append(q)

    comp_spheres = {root: {} for root in comp_qubits}
    for (target, controls), sphere in full_system.spheres.items():
        comp_spheres[find(target)][(target, controls)] = sphere

    subsystems = []
    for root in sorted(comp_qubits.keys()):
        qubits = sorted(comp_qubits[root])
        remap = {old_q: new_q for new_q, old_q in enumerate(qubits, start=1)}
        local_spheres = {
            (remap[t], frozenset(remap[c] for c in ctrls)): sph
            for (t, ctrls), sph in comp_spheres[root].items()
        }
        subsystems.append((qubits, NQubitSystem(len(qubits), local_spheres, global_phase_steps=0)))

    return subsystems


# ----------------------------------------------------------
# Test Strict Equivalence Verification (10q + 10q -> 20q)
# ----------------------------------------------------------

def verify_block_composition_equivalence() -> None:
    """
    Verifies that composing two independent 10-qubit systems in sphere space produces
    identical spheres to decoding the full 20-qubit state vector, and validates full
    2^20 vector reconstruction with fidelity, RawL2, and unit norm.
    """
    print("-" * 118)
    print(" Equivalence Verification: Block Composition (10q + 10q -> 20q) vs Full 20-Qubit Vector")
    print("-" * 118)

    # Run the same equivalence test for 20% Bell and 20% GHZ states
    for label, gen in [("20% Bell", generate_20pct_bell_vector), ("20% GHZ", generate_20pct_ghz_vector)]:
        #Generate two independent 10-qubit state vectors (fixed seeds for reproducibility)
        v1 = gen(10, random_generator=random.Random(101))
        v2 = gen(10, random_generator=random.Random(202))
        full_vec_20 = NQubitSystem.fix_value(np.kron(v1, v2))
        #Apply Decoder of full vector
        sys_direct = NQubitSystem.from_state_vector(full_vec_20)
        # Apply decoder to each one of the original 10-qubit vector separately and join them in sphere space
        sys_composed = compose_systems([
            NQubitSystem.from_state_vector(v1),
            NQubitSystem.from_state_vector(v2),
        ])
        # Comparison of dictionaries
        same_keys, max_err, _ = compare_sphere_dicts(sys_direct.spheres, sys_composed.spheres)
        check(same_keys and max_err == 0, f"Equivalence mismatch in {label}: keys={same_keys}, err={max_err}")
        # Reconstruct the 20-qubit state vector from the composed systems and compare against the joined vector
        rec_vec_20 = sys_composed.to_state_vector()
        metrics = calculate_state_metrics(full_vec_20, rec_vec_20)
        check(
            metrics["infidelity"] <= 1e-12 and abs(metrics["norm_reconstructed"] - 1.0) <= 1e-12,
            f"20-qubit reconstruction failed in {label}: {metrics}",
        )
        print(
            f"[{label:<10}] 10+10=20q | Sph:{len(sys_composed.spheres):>2} | "
            f"ExactTopo:{'YES' if same_keys else 'NO'} (StepErr={max_err}) | "
            f"F:{metrics['fidelity']:.12f} | "
            f"RawL2:{metrics['raw_l2_error']:.2e} | Norm:{metrics['norm_reconstructed']:.12f}"
        )
        del v1, v2, full_vec_20, rec_vec_20, sys_direct, sys_composed
        gc.collect()


# ---------------------------------------------------------------------------
# Test: Non-Contiguous Bell Benchmark, Blind Union-Find, 50M Extrapolation
# ---------------------------------------------------------------------------

def run_rigorous_noncontiguous_benchmark(num_blocks: int = 10, block_size: int = 20, target_total_qubits: int = 50_000_000) -> None:
    """
    Benchmarks decoding and encoding on 10 distinct 20-qubit blocks with non-contiguous
    Bell pairs. Verifies blind subsystem discovery on the composed 200-qubit system and
    extrapolates decoding/encoding times to 50M qubits.
    """
    print("\n" + "-" * 118)
    print(f" Rigorous Benchmark Test {num_blocks} distinct {block_size}q blocks (20% Non-Contiguous Bell + 80% Haar)")
    print("-" * 118)

    dec_times, enc_times, block_systems, expected_global_pairs = [], [], [], []
    # Benchmark 10 different 20-qubit blocks
    for b in range(num_blocks):
        #Vector generation
        rng = random.Random(202600 + b)
        vec, bell_pairs = generate_noncontiguous_20pct_bell_block(block_size, random_generator=rng)
        # Measure decoding time
        t0 = time.perf_counter()
        sys_b = NQubitSystem.from_state_vector(vec)
        t_dec = time.perf_counter() - t0
        # Measure encoding time
        t0 = time.perf_counter()
        rec_vec = sys_b.to_state_vector()
        t_enc = time.perf_counter() - t0
        # Validation
        metrics = calculate_state_metrics(vec, rec_vec)
        check(
            metrics["infidelity"] <= 1e-12
            and abs(metrics["norm_reconstructed"] - 1.0) <= 1e-12
            and metrics["raw_l2_error"] < 1e-6,
            f"Precision check failed in block {b + 1}: {metrics}",
        )
        dec_times.append(t_dec)
        enc_times.append(t_enc)
        block_systems.append(sys_b)

        offset = b * block_size
        for q1, q2 in bell_pairs:
            expected_global_pairs.append((q1 + offset, q2 + offset))
        # Print per block results.
        print(
            f"Block {b + 1:>2}/{num_blocks} | Bell pos: {str(bell_pairs):<18} | "
            f"Sph:{len(sys_b.spheres):>2} | F:{metrics['fidelity']:.12f} | "
            f"RawL2:{metrics['raw_l2_error']:.2e} | Dec:{t_dec:.3f}s | Enc:{t_enc:.3f}s",
            flush=True,
        )
        del vec, rec_vec
        gc.collect()

    # Blind Union-Find discovery on composed N=200 system
    full_200 = compose_systems(block_systems)

    # Discover all independent subsystems without knowing block sizes or Bell positions
    t0 = time.perf_counter()
    discovered = discover_independent_subsystems(full_200)
    t_disc = time.perf_counter() - t0

    #Separate discovered 2-qubit Bell pairs and 1-qubit separable subsystems, and verify
    discovered_pairs = sorted(tuple(qs) for qs, _ in discovered if len(qs) == 2)
    discovered_singles = [qs[0] for qs, _ in discovered if len(qs) == 1]
    check(discovered_pairs == sorted(expected_global_pairs), "Discovered Bell pairs do not match expected positions.")
    check(len(discovered_singles) == num_blocks * (block_size - 4), "Incorrect number of discovered separable qubits.")

    #Reconstruct each discovered 2-qubit pair and measure the worst aligned L2 error against |Phi+>
    bell_ref = np.array([1.0 / math.sqrt(2), 0.0, 0.0, 1.0 / math.sqrt(2)], dtype=np.complex128)
    worst_bell_l2 = max(
        calculate_state_metrics(bell_ref, local_sys.to_state_vector())["aligned_l2_error"]
        for qs, local_sys in discovered if len(qs) == 2
    )

    # Stadistical summary and extrapolation to 50M qubit
    # Compute mean, standard deviation of decoding and encoding times per block
    mean_dec = statistics.mean(dec_times)
    std_dec = statistics.stdev(dec_times) if len(dec_times) > 1 else 0.0
    mean_enc = statistics.mean(enc_times)
    std_enc = statistics.stdev(enc_times) if len(enc_times) > 1 else 0.0

    #Calculate total time for 50M qubits on 1 core and 8 cores
    total_blocks_target = target_total_qubits // block_size
    est_dec_1c = total_blocks_target * mean_dec
    est_enc_1c = total_blocks_target * mean_enc

    print("-" * 118)
    print(
        f"Blind Union-Find (N={full_200.n_qubits}): {len(discovered_pairs)} Bell pairs + "
        f"{len(discovered_singles)} separables discovered in {t_disc * 1000:.3f} ms | "
        f"MaxL2 Bell: {worst_bell_l2:.2e}"
    )
    print(
        f"Extrapolation to N={target_total_qubits:,} ({total_blocks_target:,} blocks of {block_size}q) -> "
        f"Dec: {mean_dec:.3f}+/-{std_dec:.3f}s/blk ({format_duration(est_dec_1c)} 1-core / {format_duration(est_dec_1c / 8)} 8-cores) | "
        f"Enc: {mean_enc:.3f}+/-{std_enc:.3f}s/blk ({format_duration(est_enc_1c)} 1-core / {format_duration(est_enc_1c / 8)} 8-cores)"
    )


# ---------------------------------------------------------
# Test Massive RAM Storage Stress Test (20% Bell up to 50M)
# ---------------------------------------------------------

def run_massive_bell_structure_stress(total_sizes=(1_000,10_000,100_000,500_000,1_000_000, 2_000_000, 5_000_000, 
    10_000_000, 20_000_000, 30_000_000, 50_000_000,),pool_size: int = 32,validation_samples: int = 25,) -> None:
    """
    Stresses RAM storage capacity of NQubitSystem up to 50M using a pool of 32 different decoded
    10-qubit blocks. Instantiates BlochSphere objects per block and validates 25 sampled blocks in
    a pass.
    """
    print("\n" + "-" * 118)
    print(
        f" Massive Storage Stress Test (20% Bell + 80% Sep): "
        f"Pool of {pool_size} distinct blocks | {validation_samples} samples (single pass)"
    )
    print("-" * 118)
    #Pre-decode a pool of 32 distinct 10-qubit blocks
    block_size = 10
    pool_vecs, pool_templates = [], []
    for p in range(pool_size):
        v_p = generate_20pct_bell_vector(block_size, random_generator=random.Random(4200 + p))
        sys_p = NQubitSystem.from_state_vector(v_p)
        tpl = [
            (target, tuple(controls), sphere.theta_steps, sphere.phi_steps)
            for (target, controls), sphere in sys_p.spheres.items()
        ]
        pool_vecs.append(v_p)
        pool_templates.append(tpl)
    # Scale up to 50M qubits and measure RAM & validation 
    for total_n in total_sizes:
        num_blocks = total_n // block_size
        print(f"N={total_n:>10,} ({num_blocks:>9,}x{block_size})...", end=" ", flush=True)
        try:
            t0 = time.perf_counter()
            merged_spheres = {}
            empty_fs = frozenset()
            for b in range(num_blocks):
                offset = b * block_size
                tpl = pool_templates[b % pool_size]
                for target, ctrl_tuple, t_steps, p_steps in tpl:
                    shifted_ctrl = frozenset(c + offset for c in ctrl_tuple) if ctrl_tuple else empty_fs
                    merged_spheres[(target + offset, shifted_ctrl)] = BlochSphere(t_steps, p_steps)
            full_sys = NQubitSystem(total_n, merged_spheres, global_phase_steps=0)
            t_build = time.perf_counter() - t0

            # Validate 25 sampled blocks
            t0 = time.perf_counter()
            rng_val = random.Random(9000 + total_n)
            sample_indices = {0, num_blocks - 1}
            if num_blocks > 2:
                extra_k = min(validation_samples - 2, num_blocks - 2)
                sample_indices.update(rng_val.sample(range(1, num_blocks - 1), extra_k))

            extracted = extract_blocks_single_pass(full_sys, sample_indices, block_size)
            min_fid, worst_l2 = 1.0, 0.0
            for b_idx, local_sys in extracted.items():
                rec_vec = local_sys.to_state_vector()
                m = calculate_state_metrics(pool_vecs[b_idx % pool_size], rec_vec)
                min_fid = min(min_fid, m["fidelity"])
                worst_l2 = max(worst_l2, m["aligned_l2_error"])
                check(
                    m["infidelity"] <= 1e-12 and abs(m["norm_reconstructed"] - 1.0) <= 1e-12,
                    f"Validation failed in block {b_idx}: {m}",
                )
            t_check = time.perf_counter() - t0
            # Measure packed C-Memory vs actual python RAM and print comparison against 2^N state vector.
            c_mem = full_sys.packed_memory_bytes(include_index=True)
            py_mem = fast_system_ram_bytes(full_sys)
            print(
                f"Sph:{len(full_sys.spheres):>10,} | Val:{len(sample_indices):>2} blk | "
                f"MinF:{min_fid:.12f} | MaxL2:{worst_l2:.2e} | C-Mem:{format_bytes(c_mem):>9} | "
                f"PyRAM:{format_bytes(py_mem):>10} | Vec:{format_classic_vector_tib(total_n):>15} | "
                f"Build:{t_build:.2f}s Check:{t_check:.2f}s",
                flush=True,
            )
            del merged_spheres, full_sys, extracted
            gc.collect()
        except MemoryError:
            print(f"RAM LIMIT REACHED: MemoryError at N={total_n:,}", flush=True)
            gc.collect()
            break


# -----------------------------
# Test Maximum GHZ Block in RAM
# -----------------------------

def run_max_ghz_20pct_test(candidate_ghz_sizes=(20, 22, 24, 26, 27, 28, 29, 30, 31)) -> None:
    """
    Probes increasing global GHZ block sizes from state vectors until MemoryError to determine
    the RAM ceiling and builds the full N = 5 * max_k system (20% global GHZ + 80% Haar separable)
    validating all subsystems using low-RAM GHZ verification.
    """
    print("\n" + "-" * 118)
    print(" Global Entanglement Limit: Largest GHZ Block in RAM -> 20% GHZ + 80% Separable System")
    print("-" * 118)

    max_k, max_ghz_sys, t_ghz_dec_best = 0, None, 0.0

    #discover the largest GHZ block decodable from a state vector
    for k in candidate_ghz_sizes:
        vec_bytes = 16 * (1 << k)
        print(f"Testing GHZ-{k:<2} block (vector = {format_bytes(vec_bytes):>9})...", end=" ", flush=True)
        try:
            t0 = time.perf_counter()
            ghz_vec = generate_ghz_state_vector(k)
            sys_ghz = NQubitSystem.from_state_vector(ghz_vec)
            t_dec = time.perf_counter() - t0

            print(f"OK | Sph:{len(sys_ghz.spheres):>2} | Dec:{t_dec:.2f}s", flush=True)
            max_k, max_ghz_sys, t_ghz_dec_best = k, sys_ghz, t_dec
            del ghz_vec
            gc.collect()
        except MemoryError:
            print(f"RAM LIMIT REACHED at GHZ-{k}", flush=True)
            gc.collect()
            break

    if max_k == 0 or max_ghz_sys is None:
        print("No GHZ block could be constructed.")
        return

    # build N_total = 5 * max_k (20% global GHZ + 80% separable)
    total_n = 5 * max_k
    n_sep = total_n - max_k
    print("-" * 118)
    print(f" Building maximum 20% GHZ system: N = {total_n} qubits (GHZ-{max_k} + {n_sep} separable)")

    t0 = time.perf_counter()
    subsystems = [max_ghz_sys]
    orig_sep_vecs, sep_sizes = [], []
    rem, seed_idx = n_sep, 0
    while rem > 0:
        chunk = min(16, rem)
        v_sep = generate_separable_state_vector(chunk, random_generator=random.Random(7000 + total_n + seed_idx))
        orig_sep_vecs.append(v_sep)
        sep_sizes.append(chunk)
        subsystems.append(NQubitSystem.from_state_vector(v_sep))
        rem -= chunk
        seed_idx += 1

    full_sys = compose_systems(subsystems)
    t_build_sep = time.perf_counter() - t0

    # avoids allocating a 4 GiB reference vector while reconstructing rec_ghz
    t0 = time.perf_counter()
    rec_ghz = extract_block(full_sys, start_qubit=1, block_size=max_k).to_state_vector()
    m_ghz = validate_ghz_vector_low_ram(rec_ghz)
    min_fid = m_ghz["fidelity"]
    worst_l2 = m_ghz["aligned_l2_error"]
    del rec_ghz
    gc.collect()

    cursor = max_k + 1
    for v_sep, chunk in zip(orig_sep_vecs, sep_sizes):
        rec_sep = extract_block(full_sys, start_qubit=cursor, block_size=chunk).to_state_vector()
        m_sep = calculate_state_metrics(v_sep, rec_sep)
        min_fid = min(min_fid, m_sep["fidelity"])
        worst_l2 = max(worst_l2, m_sep["aligned_l2_error"])
        cursor += chunk
    t_rec = time.perf_counter() - t0

    c_mem = full_sys.packed_memory_bytes(include_index=True)
    py_mem = real_python_memory_bytes(full_sys)
    print(
        f"N={total_n} (GHZ-{max_k} + {n_sep} sep) | Sph:{len(full_sys.spheres)} | "
        f"MinF:{min_fid:.12f} | MaxL2:{worst_l2:.2e} | C-Mem:{format_bytes(c_mem)} | "
        f"PyRAM:{format_bytes(py_mem)} | Classic Vec:{format_classic_vector_tib(total_n)} | "
        f"DecGHZ:{t_ghz_dec_best:.2f}s + Sep:{t_build_sep:.2f}s | Rec:{t_rec:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    BlochSphere.set_bits(32)
    NQubitSystem.MAX_NUM_QUBITS = max(getattr(NQubitSystem, "MAX_NUM_QUBITS", 63), 100_000_000)

    verify_block_composition_equivalence()
    run_rigorous_noncontiguous_benchmark(num_blocks=10, block_size=20, target_total_qubits=50_000_000)
    run_massive_bell_structure_stress()
    run_max_ghz_20pct_test()