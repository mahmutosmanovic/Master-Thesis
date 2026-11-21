import math
import random
import numpy as np
from environment.immutables import MovementDim

class Vector:
    def __init__(self, x=0, y=0, z=0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    def __repr__(self):
        return f"[{self.x}, {self.y}, {self.z}]"

    def norm(self, order=2):
        return (self.x**order + self.y**order + self.z**order)**(1/order)

    def unit(self):
            n = self.norm()
            if n > 1e-8:
                self.x /= n
                self.y /= n
                self.z /= n
            else:
                self.x = 0
                self.y = 0
                self.z = 0
            return self

    def distance(self, vec_other):
        dist_vec = self.add(vec_other.scale(-1))
        return dist_vec.norm()
    
    def random_unit(self, dim, rng):
        match dim:
            case MovementDim.TWO_D:
                return self.random_unit_2d(rng)
            case MovementDim.THREE_D:
                return self.random_unit_3d(rng)
            case _:
                raise NotImplementedError()

    def random_unit_2d(self, rng):
        if rng == None:
            raise TypeError("rng is None")

        self.x = rng.uniform(-1, 1)
        self.y = rng.uniform(-1, 1)
        self.z = float(0)
        self.unit()
        return self

    def random_unit_3d(self, rng):
        if rng == None:
            raise TypeError("rng is None")
        
        self.x = rng.uniform(-1, 1)
        self.y = rng.uniform(-1, 1)
        self.z = rng.uniform(-1, 1)
        self.unit()
        return self

    def to_numpy(self):
        return np.array([self.x, self.y, self.z])
    
    def rotate_z(self, deg):
        rad = math.radians(deg)
        cos_t = math.cos(rad)
        sin_t = math.sin(rad)

        # save old values
        x = self.x
        y = self.y

        # rotate around z-axis
        self.x = x * cos_t - y * sin_t
        self.y = x * sin_t + y * cos_t
        return self
    
    def scale(self, k, in_place=False):
        if in_place:
            self.x *= k
            self.y *= k
            self.z *= k
            return self
        else:
            x = self.x * k
            y = self.y * k
            z = self.z * k
            return Vector(x, y, z)
        
        
    def add(self, vec3d, in_place=False):
        if in_place:
            self.x += vec3d.x
            self.y += vec3d.y
            self.z += vec3d.z
            return self
        else:
            x = self.x + vec3d.x
            y = self.y + vec3d.y
            z = self.z + vec3d.z
            return Vector(x, y, z)

    def setter(self, vec3d):
        self.x = vec3d.x
        self.y = vec3d.y
        self.z = vec3d.z

    def getter(self):
        return Vector(self.x, self.y, self.z)





# --- Fast scalar/3-vector helpers --------------------------------------------
# Drop-in replacements for np.linalg.norm / np.cross / np.clip on single 3-vectors
# and scalars. They perform exactly the same floating-point operations as numpy
# (same dtype promotion, same operation order), so results are bit-identical;
# they only skip numpy's per-call dispatch overhead.

def _norm(v):
    """np.linalg.norm(v) for a 1-D vector (numpy computes sqrt(x.dot(x)))."""
    v = np.asarray(v)
    if v.dtype.kind not in "fc":
        v = v.astype(float)
    v = v.ravel(order="K")
    return np.sqrt(v.dot(v))


def _cross3(a, b):
    """np.cross(a, b) for two length-3 vectors (numpy: cp0 = a1*b2 - a2*b1, ...)."""
    dtype = np.promote_types(a.dtype, b.dtype)
    a0, a1, a2 = a.astype(dtype, copy=False)
    b0, b1, b2 = b.astype(dtype, copy=False)
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], dtype=dtype)


def _clip(x, lo, hi):
    """np.clip for a scalar: minimum(maximum(x, lo), hi), NaN passes through."""
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x
