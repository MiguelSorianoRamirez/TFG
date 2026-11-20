import math
import operator


class BlochSphere:
    """
    Each instance of this class is a Bloch Sphere defined by its theta and phi angles.

    Instead of using floating-point numbers, we divide the sphere into exact positions, steps.

    The design emulates a uint32_t in C. Addition and subtraction are performed using a bitmask,
    which acts as a modulo operation, handling overflows and keeping the value within one lap.
    """

    BITS = 32  # uint32_t standard
    STEPS = 1 << BITS  # 2^32 angular positions
    MASK = STEPS - 1  # 0xFFFFFFFF bitmask for modulo 2^32
    DELTA = (2.0 * math.pi) / STEPS  # Radians per step (~1.4629e-9 rad)
    ZERO_TOLERANCE_STEPS = 0

    __slots__ = ("theta_steps", "phi_steps")  # Avoids per-instance __dict__, minimizing RAM overhead

    def __init__(self, theta_steps: int = 0, phi_steps: int = 0):
        """
        Stores angles as integer steps wrapped to [0, STEPS - 1].
        Uses operator.index to strictly enforce integer types and avoid silent float truncation.
        """
        try:
            t_steps = operator.index(theta_steps)
            p_steps = operator.index(phi_steps)
        except TypeError as exc:
            raise TypeError("BlochSphere expects integer steps.") from exc

        self.theta_steps = t_steps & self.MASK
        self.phi_steps = p_steps & self.MASK
        self.apply_physical_constraints()

    @classmethod
    def set_bits(cls, bits: int) -> None:
        """
        Updates the bit-width resolution and recomputes STEPS,
        MASK, and DELTA for precision benchmarks.
        """
        b = operator.index(bits)
        if b < 2 or b > 64:
            raise ValueError("Bit resolution must be an integer between 2 and 64.")
        cls.BITS = b
        cls.STEPS = 1 << b
        cls.MASK = cls.STEPS - 1
        cls.DELTA = (2.0 * math.pi) / cls.STEPS

    @classmethod
    def from_radians(cls, theta_rad: float, phi_rad: float = 0.0) -> "BlochSphere":
        """Creates a BlochSphere directly from angles in radians."""
        return cls(cls.rad_to_int(theta_rad), cls.rad_to_int(phi_rad))

    @classmethod
    def rad_to_int(cls, radians: float) -> int:
        """Transforms an angle in radians to the closest step wrapped to [0, STEPS - 1]."""
        if not math.isfinite(radians):
            raise ValueError("Angle in radians must be a finite number.")
        return round(radians / cls.DELTA) & cls.MASK

    @classmethod
    def is_effectively_zero(cls, angle_steps: int) -> bool:
        """Checks if the angle step falls in the zero-tolerance window around 0."""
        angle = operator.index(angle_steps) & cls.MASK
        if cls.ZERO_TOLERANCE_STEPS == 0:
            return angle == 0
        distance_to_zero = min(angle, cls.STEPS - angle)
        return distance_to_zero <= cls.ZERO_TOLERANCE_STEPS

    def apply_physical_constraints(self) -> None:
        """Snaps angles to 0 when they fall in the zero-tolerance window."""
        if self.ZERO_TOLERANCE_STEPS > 0:
            if self.is_effectively_zero(self.theta_steps):
                self.theta_steps = 0
            if self.is_effectively_zero(self.phi_steps):
                self.phi_steps = 0

    def is_redundant(self, has_controls: bool) -> bool:
        """
        Determines whether the sphere represents an operation that can be pruned:
        - Unitary sphere (has_controls=False): redundant whenever theta == 0 (north pole |0>)
        - Controlled sphere (has_controls=True): both theta == 0 and phi == 0 are required
          to prune the sphere
        """
        theta_is_zero = self.is_effectively_zero(self.theta_steps)
        if not has_controls:
            return theta_is_zero
        return theta_is_zero and self.is_effectively_zero(self.phi_steps)

    @property
    def theta_rad(self) -> float:
        """Returns theta in radians in the interval [0, 2*pi)."""
        return self.theta_steps * self.DELTA

    @property
    def phi_rad(self) -> float:
        """Returns phi in radians in the interval [0, 2*pi)."""
        return self.phi_steps * self.DELTA

    @classmethod
    def packed_angle_bytes(cls) -> int:
        """Returns the byte size of the (theta, phi) register pair (8 bytes at 32 bits)."""
        return 2 * ((cls.BITS + 7) // 8)

    def __eq__(self, other) -> bool:
        """Compares two Bloch spheres using shortest circular step distance."""
        if not isinstance(other, BlochSphere):
            return False

        diff_theta = abs(self.theta_steps - other.theta_steps)
        diff_theta = min(diff_theta, self.STEPS - diff_theta)

        diff_phi = abs(self.phi_steps - other.phi_steps)
        diff_phi = min(diff_phi, self.STEPS - diff_phi)

        return diff_theta <= self.ZERO_TOLERANCE_STEPS and diff_phi <= self.ZERO_TOLERANCE_STEPS

    def __hash__(self) -> int:
        return hash((self.theta_steps, self.phi_steps))

    def __repr__(self) -> str:
        return f"(theta_steps={self.theta_steps}, phi_steps={self.phi_steps})"