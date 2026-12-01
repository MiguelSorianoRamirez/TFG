import math
import operator
import numpy as np
from blochSphere import BlochSphere
import doki


def _mask_to_controls(prefix_mask: int, target_qubit: int) -> frozenset:
    """Converts a (target_qubit - 1)-bit control mask into a frozenset of 1-based control indices."""
    controls = []
    rem = prefix_mask
    while rem:
        lsb = rem & -rem #we aisle the first bit on the right
        bit_pos = lsb.bit_length() - 1 #guess in which position is that bit starting by the right
        controls.append(target_qubit - 1 - bit_pos)
        rem ^= lsb #turn off that bit on the next iteration 
    return frozenset(controls)


class NQubitSystem:
    # Mirrors Doki platform.h NATURAL_BITS (sizeof(intmax_t) * 8 - 1)
    MAX_NUM_QUBITS = 10000

    def __init__(self, n_qubits: int, spheres: dict, global_phase_steps: int = 0):
        n_q = operator.index(n_qubits)
        if n_q < 1 or n_q > self.MAX_NUM_QUBITS:
            raise ValueError(f"n_qubits must be between 1 and {self.MAX_NUM_QUBITS}.")
        self.n_qubits = n_q
        self.spheres = spheres
        self.global_phase_steps = operator.index(global_phase_steps) & BlochSphere.MASK

    @staticmethod
    def fix_value(vector: np.ndarray, min_r: float = -1.0, min_i: float = -1.0,
                  max_r: float = 1.0, max_i: float = 1.0) -> np.ndarray:
        """
        Mirrors Doki platform.h fix_value(COMPLEX_TYPE a, ...):
        Clamps the real and imaginary parts of all amplitudes to [-1.0, 1.0].
        """
        real_clamped = np.clip(vector.real, min_r, max_r)
        imag_clamped = np.clip(vector.imag, min_i, max_i)
        return real_clamped + 1j * imag_clamped

    @staticmethod
    def log2_64(value: int) -> int:
        """Mirrors Doki platform.h log2_64(uint64_t value)."""
        return operator.index(value).bit_length() - 1

    def packed_memory_bytes(self, include_index: bool = True) -> int:
        """
        Returns the theoretical memory footprint in bytes of this sphere system:
        - Header: 2 bytes (n_qubits) + ceil(BITS/8) bytes (global_phase_steps)
        - Per active sphere: packed_angle_bytes() (8 B at 32-bit, 4 B at 16-bit)
          plus 4 bytes (uint32_t, N <= 32) or 8 bytes (uint64_t, N > 32) if stored sparsely
        """
        header_bytes = 2 + ((BlochSphere.BITS + 7) // 8)
        index_bytes = (4 if self.n_qubits <= 32 else 8) if include_index else 0
        bytes_per_sphere = BlochSphere.packed_angle_bytes() + index_bytes
        return header_bytes + len(self.spheres) * bytes_per_sphere

    def to_state_vector(self) -> np.ndarray:
        """
        Reconstructs the full N-qubit state vector from the Bloch sphere dictionary.
        """
        delta = BlochSphere.DELTA
        mask = BlochSphere.MASK

        # Classify by target qubit once
        unitary_by_target = [None] * (self.n_qubits + 1)
        controlled_by_target = [[] for _ in range(self.n_qubits + 1)]
        for (target, control_set), sphere in self.spheres.items():
            if not control_set:
                unitary_by_target[target] = sphere
            else:
                controlled_by_target[target].append((control_set, sphere))

        amplitudes = np.array([1.0 + 0j], dtype=np.complex128)

        for i in range(1, self.n_qubits + 1):
            num_prefixes = 1 << (i - 1) 
            base_unitary_sphere = unitary_by_target[i]
            ctrl_list = controlled_by_target[i]

            if len(ctrl_list) > i:
                # Create two arrays, one for each posible prefix where we will 
                # allocate each sphere in each position
                eff_theta_steps = np.zeros(num_prefixes, dtype=np.int64)
                eff_phi_steps = np.zeros(num_prefixes, dtype=np.int64)

                # Sets unitary spheres on 0 position and devide theta 
                # by 2 because unitary spheres save 2theta eff
                if base_unitary_sphere is not None:
                    eff_theta_steps[0] = base_unitary_sphere.theta_steps >> 1
                    eff_phi_steps[0] = base_unitary_sphere.phi_steps

                # For each control sphere we get its binary index ctrl_mask
                # and save its angles in that position
                for control_set, sphere in ctrl_list:
                    ctrl_mask = sum(1 << (i - 1 - k) for k in control_set)
                    eff_theta_steps[ctrl_mask] = (eff_theta_steps[ctrl_mask] + sphere.theta_steps) & mask
                    eff_phi_steps[ctrl_mask] = (eff_phi_steps[ctrl_mask] + sphere.phi_steps) & mask #guarantees sum is on module

                for bit in range(i - 1):
                    t_view = eff_theta_steps.reshape(-1, 2, 1 << bit) #separe the branches t_view[:, 0, :] branch 0 | t_view[:, 1, :] branch 1
                    t_view[:, 1, :] = (t_view[:, 1, :] + t_view[:, 0, :]) & mask
                    p_view = eff_phi_steps.reshape(-1, 2, 1 << bit) # updated directly in eff_thetta_steps and eff_phi_steps
                    p_view[:, 1, :] = (p_view[:, 1, :] + p_view[:, 0, :]) & mask 
            else:
                # If there are not too much controlled spheres, we fill the array
                # with the angles of the unitary sphere or 0 if it was prunned
                if base_unitary_sphere is not None:
                    eff_theta_steps = np.full(num_prefixes, base_unitary_sphere.theta_steps >> 1, dtype=np.int64)
                    eff_phi_steps = np.full(num_prefixes, base_unitary_sphere.phi_steps, dtype=np.int64)
                else:
                    eff_theta_steps = np.zeros(num_prefixes, dtype=np.int64)
                    eff_phi_steps = np.zeros(num_prefixes, dtype=np.int64)
                #Generate all prefixes
                if ctrl_list:
                    prefixes = np.arange(num_prefixes, dtype=np.int64)
                    for control_set, sphere in ctrl_list:
                        ctrl_mask = sum(1 << (i - 1 - k) for k in control_set)
                        active_branches = (prefixes & ctrl_mask) == ctrl_mask #Return ture on the branches where all controles are 1 and add the angles of that sphere only on those positions
                        eff_theta_steps[active_branches] = (eff_theta_steps[active_branches] + sphere.theta_steps) & mask
                        eff_phi_steps[active_branches] = (eff_phi_steps[active_branches] + sphere.phi_steps) & mask
            
            #Convert steps to radians and calculates eiφ = cos(φ) + i·sin(φ)
            theta_rad = eff_theta_steps * delta
            phi_rad = eff_phi_steps * delta
            phase_factor = np.cos(phi_rad) + 1j * np.sin(phi_rad)

            #Calculate new amplitudes when qubit i is 0 and 1
            branch_0 = amplitudes * np.cos(theta_rad)
            branch_1 = amplitudes * np.sin(theta_rad) * phase_factor

            amplitudes = np.empty(num_prefixes << 1, dtype=np.complex128)
            amplitudes[0::2] = branch_0
            amplitudes[1::2] = branch_1

        #When N qubits are finished we apply global phase to all the vector.
        global_phase_rad = self.global_phase_steps * delta
        global_phase_factor = complex(math.cos(global_phase_rad), math.sin(global_phase_rad))
        return self.fix_value(amplitudes * global_phase_factor)

    @classmethod
    def from_state_vector(cls, state_vector):
        """
        Compresses a 2^N state vector into a dictionary of Bloch spheres.
        """
        EPSILON = 1e-10 #to consider when the amplitude is null
        TWO_PI = 2.0 * math.pi
        state_arr = np.asarray(state_vector, dtype=np.complex128)
        num_amplitudes = state_arr.size

        if state_arr.ndim != 1 or num_amplitudes < 2 or (num_amplitudes & (num_amplitudes - 1)) != 0:
            raise ValueError("The length of the vector must be a power of 2 greater than or equal to 2.")
        if not np.all(np.isfinite(state_arr)):
            raise ValueError("Vector cannot contain NaN or infinite amplitudes.")

        #Calculate how many qubits has the vector 
        n_qubits = cls.log2_64(num_amplitudes)
        mask = BlochSphere.MASK
        delta = BlochSphere.DELTA

        # Vectorized normalization (L2 norm) + Doki's fix_value clamp
        norm_factor = float(np.linalg.norm(state_arr))
        if norm_factor == 0.0 or not math.isfinite(norm_factor):
            raise ValueError("Vector cannot be infinite or null.")
        normalized_vector = cls.fix_value(state_arr / norm_factor)

        # Extracts global phase from the first non-zero amplitude
        global_phase_rad = 0.0
        non_zero_indices = np.flatnonzero(np.abs(normalized_vector) > EPSILON)
        if non_zero_indices.size > 0:
            first_idx = int(non_zero_indices[0])
            global_phase_rad = float(np.angle(normalized_vector[first_idx]))

        # Quantify the global phase to steps and turns the vector to opposite direction.
        global_phase_steps = BlochSphere.rad_to_int(global_phase_rad)
        phase_correction = complex(math.cos(-global_phase_rad), math.sin(-global_phase_rad))
        rotated_vector = cls.fix_value(normalized_vector * phase_correction)

        def canonicalize_float_angle(angle: float) -> float:
            #keeps the angles to [0, 2pi) and cleans the residual angle
            angle %= TWO_PI
            if angle < 1e-11 or abs(angle - TWO_PI) < 1e-11:
                return 0.0
            return angle

        #Calculates the modulo, probability and phase for each one of the 2^N amplitudes
        magnitudes = np.abs(rotated_vector)
        probabilities = magnitudes ** 2
        phases_rad = np.angle(rotated_vector)

        extracted_spheres = {}
        # Tracks accumulated phase from all qubits < i for every (i-1)-bit prefix
        cum_prior_phase = np.zeros(1, dtype=np.float64)

        for i in range(1, n_qubits + 1):
            num_prefixes = 1 << (i - 1)
            subblock_size = 1 << (n_qubits - i)

            # Reorganize the probabilities in blocks of prefix, bit of cubit i
            # and rest of qubit. Adds all the probabilities of the remaining qubits
            # and applies sqrt to obtain the effective norms in all the prefixes at
            # the same time
            probs_view = probabilities.reshape(num_prefixes, 2, subblock_size)
            p0_all = np.sqrt(probs_view[:, 0, :].sum(axis=1))
            p1_all = np.sqrt(probs_view[:, 1, :].sum(axis=1))

            # For each prefix, takes the first amplitude of the subblock 1 where all
            # next qubits value is 0 and reads module and phase.    
            primary_mags = magnitudes.reshape(num_prefixes, 2, subblock_size)[:, 1, 0]
            primary_phases = phases_rad.reshape(num_prefixes, 2, subblock_size)[:, 1, 0]

            # Marks which prefixes has not nule probability and which ones has primary 
            # not null amplitude.
            alive_theta_mask = (p0_all >= EPSILON) | (p1_all >= EPSILON)
            alive_phi_mask = primary_mags > EPSILON

            #Check if all prefixes are active.
            if (
                BlochSphere.ZERO_TOLERANCE_STEPS == 0
                and bool(np.all(alive_theta_mask))
                and bool(np.all(alive_phi_mask))
            ):
                #Calculates if total efective angle = arctan2(p1,p2) of each prefix.
                #For unitary spheres, its quantified and multiplied by two, if its zero,
                #its cleant for not to keep noise on the controlled ones.
                theta_vals = np.arctan2(p1_all, p0_all)
                unitary_theta_steps_raw = round(float(theta_vals[0]) / delta) & mask
                unitary_theta_steps = (unitary_theta_steps_raw << 1) & mask
                if unitary_theta_steps == 0:
                    theta_vals[0] = 0.0

                #substract the phase of each prefix to the accumulated phase introduced by previous qubits.
                phi_vals = primary_phases - cum_prior_phase

                #Substract the contribution of the smaller subgroups, leavintg in each position
                # the incremental angle of that controlled sphere.
                for bit in range(i - 1):
                    t_view = theta_vals.reshape(-1, 2, 1 << bit)
                    t_view[:, 1, :] -= t_view[:, 0, :]
                    p_view = phi_vals.reshape(-1, 2, 1 << bit)
                    p_view[:, 1, :] -= p_view[:, 0, :]

                # Canonicalize modulo 2*pi
                theta_vals = np.mod(theta_vals, TWO_PI)
                theta_vals[(theta_vals < 1e-11) | (np.abs(theta_vals - TWO_PI) < 1e-11)] = 0.0

                phi_vals = np.mod(phi_vals, TWO_PI)
                phi_vals[(phi_vals < 1e-11) | (np.abs(phi_vals - TWO_PI) < 1e-11)] = 0.0

                #Quantifies the angle to steps rounding to the closest one
                theta_steps_arr = np.rint(theta_vals / delta).astype(np.int64) & mask
                theta_steps_arr[0] = unitary_theta_steps
                phi_steps_arr = np.rint(phi_vals / delta).astype(np.int64) & mask

                # Applies unitary pruning criteria and creates the sphere
                if theta_steps_arr[0] != 0:
                    extracted_spheres[(i, frozenset())] = BlochSphere(
                        int(theta_steps_arr[0]), int(phi_steps_arr[0])
                    )

                # Applies controlled sphere pruning criteria and create the bloch spheres
                non_red_ctrl = np.flatnonzero((theta_steps_arr[1:] != 0) | (phi_steps_arr[1:] != 0)) + 1
                for p in non_red_ctrl.tolist():
                    extracted_spheres[(i, _mask_to_controls(p, i))] = BlochSphere(
                        int(theta_steps_arr[p]), int(phi_steps_arr[p])
                    )

                # Propagate retained phases to qubit i + 1
                if i < n_qubits:
                    total_target_phi = np.where(phi_steps_arr != 0, phi_vals, 0.0)
                    if theta_steps_arr[0] == 0:
                        total_target_phi[0] = 0.0
                    for bit in range(i - 1):
                        p_view = total_target_phi.reshape(-1, 2, 1 << bit)
                        p_view[:, 1, :] += p_view[:, 0, :]
                    next_prior = np.empty(num_prefixes << 1, dtype=np.float64)
                    next_prior[0::2] = cum_prior_phase
                    next_prior[1::2] = cum_prior_phase + total_target_phi
                    cum_prior_phase = next_prior
            else:
                # Calculate theta eff in all the prefix and prepares two lists to keep 
                # only not null spheres for this qubit
                eff_theta_all = np.arctan2(p1_all, p0_all)
                active_theta_list = []
                active_phi_list = []

                # Process the unitary sphere. If the amplitude is not redundant, we keep it in extracted spheres and save its angles on the
                # active lists to substract them to the controlled ones.
                raw_theta_eff_0 = float(eff_theta_all[0])
                theta_steps_0 = (BlochSphere.rad_to_int(raw_theta_eff_0) << 1) & mask
                phi_rad_0 = float(primary_phases[0]) if alive_phi_mask[0] else 0.0
                unitary_sphere = BlochSphere(theta_steps_0, BlochSphere.rad_to_int(phi_rad_0))
                if not unitary_sphere.is_redundant(has_controls=False):
                    extracted_spheres[(i, frozenset())] = unitary_sphere
                    if unitary_sphere.theta_steps:
                        active_theta_list.append((0, canonicalize_float_angle(2.0 * raw_theta_eff_0) / 2.0))
                    if unitary_sphere.phi_steps:
                        active_phi_list.append((0, canonicalize_float_angle(phi_rad_0)))

                # skip all dead prefixes amplitude 0 
                alive_ctrl_prefixes = np.flatnonzero(alive_theta_mask[1:] | alive_phi_mask[1:]) + 1
                for p in alive_ctrl_prefixes.tolist():
                    #If prefix p is still alive in probability, add the theta of previous active
                    #spheres whose mask sub_m is contained and substract to theta eff
                    if alive_theta_mask[p]:
                        acc_theta = 0.0
                        for sub_m, val in active_theta_list:
                            if (p & sub_m) == sub_m:
                                acc_theta += val
                        theta_rad = canonicalize_float_angle(float(eff_theta_all[p]) - acc_theta)
                    else:
                        theta_rad = 0.0

                    if alive_phi_mask[p]:
                        acc_phi = 0.0
                        for sub_m, val in active_phi_list:
                            if (p & sub_m) == sub_m:
                                acc_phi += val
                        phi_rad = canonicalize_float_angle(
                            float(primary_phases[p]) - acc_phi - float(cum_prior_phase[p])
                        )
                    else:
                        phi_rad = 0.0

                    #Quantifies the obtained angles and if the sphere is not redundant its 
                    # saved on the dictionary and added to the active list for bigger prefixes
                    new_sphere = BlochSphere(
                        BlochSphere.rad_to_int(theta_rad),
                        BlochSphere.rad_to_int(phi_rad),
                    )
                    if not new_sphere.is_redundant(has_controls=True):
                        extracted_spheres[(i, _mask_to_controls(p, i))] = new_sphere
                        if new_sphere.theta_steps:
                            active_theta_list.append((p, theta_rad))
                        if new_sphere.phi_steps:
                            active_phi_list.append((p, phi_rad))

                # Propagate retained phases to qubit i + 1
                if i < n_qubits:
                    next_prior = np.empty(num_prefixes << 1, dtype=np.float64)
                    next_prior[0::2] = cum_prior_phase
                    if not active_phi_list:
                        next_prior[1::2] = cum_prior_phase
                    elif len(active_phi_list) <= i:
                        total_target_phi = np.zeros(num_prefixes, dtype=np.float64)
                        prefixes = np.arange(num_prefixes, dtype=np.int64)
                        for sub_m, val in active_phi_list:
                            if sub_m == 0:
                                total_target_phi += val
                            else:
                                total_target_phi[(prefixes & sub_m) == sub_m] += val
                        next_prior[1::2] = cum_prior_phase + total_target_phi
                    else:
                        total_target_phi = np.zeros(num_prefixes, dtype=np.float64)
                        for sub_m, val in active_phi_list:
                            total_target_phi[sub_m] += val
                        for bit in range(i - 1):
                            p_view = total_target_phi.reshape(-1, 2, 1 << bit)
                            p_view[:, 1, :] += p_view[:, 0, :]
                        next_prior[1::2] = cum_prior_phase + total_target_phi
                    cum_prior_phase = next_prior

        return cls(n_qubits, extracted_spheres, global_phase_steps)

    def to_doki_registry(self, verbose: int = 0):
        """Creates a native C Doki quantum registry from this Bloch sphere system."""
        return doki.registry_new_data(self.n_qubits, self.to_state_vector(), verbose)

    @classmethod
    def from_doki_registry(cls, registry, n_qubits: int, verbose: int = 0):
        """Extracts a canonical state vector from a C Doki registry and builds the sphere system."""
        num_amplitudes = 1 << n_qubits
        canonical_vector = np.array(
            [doki.registry_get(registry, idx, 1, verbose) for idx in range(num_amplitudes)],
            dtype=np.complex128,
        )
        return cls.from_state_vector(canonical_vector)