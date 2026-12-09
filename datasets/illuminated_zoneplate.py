"""Width-dependent Fresnel propagation for a Gaussian-illuminated zone plate."""
import numpy as np

from datasets.zoneplate_initialization import _pair, pupil_from_mat, resample_optical_field


class IlluminatedZonePlate:
    """Evaluate the original discrete Fresnel convolution on its central window.

    a=(R/w_in)^2, with a=0 for uniform illumination. The axial offset from
    the nominal pupil-to-sample distance is measured in micrometres.
    """
    def __init__(self, path, wavelength, nominal_distance, pitch, shape, power):
        self.pitch = _pair(pitch)
        self.shape = tuple(_pair(shape, integer=True))
        self.wavelength, self.distance, self.power = map(float, (wavelength, nominal_distance, power))
        optical_values = np.array([self.wavelength, self.distance, self.power])
        if not np.all(np.isfinite(optical_values) & (optical_values > 0)):
            raise ValueError("Wavelength, nominal distance and power must be positive and finite")
        pupil, meta = pupil_from_mat(path)
        n = pupil.shape[0]
        support = np.flatnonzero(np.any(pupil != 0, axis=0))
        rows = np.flatnonzero(np.any(pupil != 0, axis=1))
        y = np.arange(rows[0], rows[-1] + 1)
        x = np.arange(support[0], support[-1] + 1)
        self.pupil = np.ascontiguousarray(pupil[y[0]:y[-1]+1, x[0]:x[-1]+1])
        self.dx = meta["pixel_size_m"]
        radius = self.radius_m = meta["diameter_m"] / 2
        cy, cx = meta["center_yx"]
        self.radial2 = [((i-c) * self.dx / radius)**2 for i,c in ((y,cy),(x,cx))]
        start = (n+1)//2 - 75
        out = np.arange(start, start+150)
        self.kernel2 = []
        for axis in (y,x):
            indices = out[:,None] + (n+1)//2 - axis
            if indices.min() < 0 or indices.max() >= n:
                raise ValueError("Optical convolution would wrap")
            self.kernel2.append(((indices + 1 - (n+1)/2 - 2.5) * self.dx)**2)

    def _illumination_kernels(self, a, b, z):
        return [np.exp((1j*np.pi/(self.wavelength*z))*k + (-a+1j*b)*r)
                for k,r in zip(self.kernel2, self.radial2)]

    def field(self, a, dz_um=0., derivatives=False, *, width_only=False, b=0.,
              curvature_derivative=False):
        """Exact field. Optional edge phase b = pi R^2 C_in / wavelength.

        Tangents are ordered a, axial offset (unless width_only), and b
        (when curvature_derivative is requested).
        """
        z = self.distance + dz_um * 1e-6
        if not np.isfinite(a) or a < 0 or not np.isfinite(b) or not np.isfinite(z) or z <= 0:
            raise ValueError("Invalid pupil illumination or propagation distance")
        # Separable Fresnel chirp and incident amplitude at every pupil pixel.
        left, right = self._illumination_kernels(a, b, z)
        left_pupil = left @ self.pupil
        def sample(central):
            return resample_optical_field(central, self.dx, self.pitch, self.shape)
        field = sample(left_pupil @ right.T)
        energy = np.vdot(field, field).real
        if not np.isfinite(energy) or energy <= 0:
            raise FloatingPointError("The propagated field has no finite, nonzero power")
        scale = np.sqrt(self.power / energy)
        probe = scale * field
        tangents = []
        if derivatives:
            factors = [tuple(-r for r in self.radial2)]
            if not width_only:
                factors.append(tuple((-1j*np.pi*1e-6/(self.wavelength*z*z))*k for k in self.kernel2))
            if curvature_derivative:
                factors.append(tuple(1j*r for r in self.radial2))
            for dy, dx in factors:
                derivative = sample(((left*dy) @ self.pupil) @ right.T + left_pupil @ (right*dx).T)
                tangent = scale*derivative
                tangents.append(tangent - probe*(np.vdot(probe,tangent).real/self.power))
        return probe, tangents

    def radial_taylor_basis(self, a, b, degree):
        """Propagate the Taylor coefficients in (-a + i b) at one exact center.

        Split (rho² - 1/2)^k/k! over its two axes, reusing each expensive
        left multiplication. The subtracted half is restored analytically.
        """
        left, right = self._illumination_kernels(a, b, self.distance)
        ry, rx = [r - .25 for r in self.radial2]
        left_products, right_powers = [], []
        basis = np.empty((degree+1, np.prod(self.shape)), dtype=np.complex128)
        for k in range(degree+1):
            if k:
                left = left * (ry / k)
                right = right * (rx / k)
            left_products.append(left @ self.pupil)
            right_powers.append(right.T)
            central = sum(left_products[j] @ right_powers[k-j] for j in range(k+1))
            full = resample_optical_field(central, self.dx, self.pitch, self.shape)
            basis[k] = full.ravel()
        return basis


class CurvedPupil:
    """Fixed-power Gaussian-illuminated field and complex optical derivative.

    Expand in the complex parameter t=-a+i*b about the latest center.
    Recenter at a distance of 2*spacing. With spacing=.25, |delta t|<=.5
    and |rho²-.5|<=.5, the centered pupil exponential has argument <=.25.
    """
    degree = 6

    def __init__(self, lens, spacing):
        self.lens = lens
        self.spacing = spacing
        self.center = None
        self.basis = self.gram = None

    def field(self, a, b):
        """Return P and its horizontal complex tangent D.

        For detected intensity, -D and iD are equivalent to dP/da and
        dP/db, respectively: they differ only by imaginary multiples of P.
        """
        t = complex(-a, b)
        if a < 0 or not np.isfinite(t):
            raise ValueError("Expected finite a>=0 and signed b")
        if self.center is None or abs(t-self.center) > 2*self.spacing:
            self.basis = self.lens.radial_taylor_basis(a, b, self.degree)
            # np.conj(basis) would duplicate all full-resolution fields.
            self.gram = np.empty((self.degree+1, self.degree+1), complex)
            for k in range(self.degree+1):
                for j in range(k+1):
                    self.gram[j,k] = np.vdot(self.basis[j], self.basis[k])
                    self.gram[k,j] = self.gram[j,k].conjugate()
            self.center = t
        delta = t-self.center
        order = np.arange(self.degree+1)
        coeff = delta**order
        derivative = np.r_[0., order[1:]*coeff[:-1]]
        product = self.gram @ coeff
        energy = np.vdot(coeff, product).real
        if not np.isfinite(energy) or energy <= 0:
            raise FloatingPointError("Propagated pupil has no finite positive power")
        # Restore exp(delta/2). Its modulus cancels in the fixed-power probe,
        # and its derivative cancels in the complex-orthogonal tangent.
        factor = np.sqrt(self.lens.power/energy)*np.exp(.5j*delta.imag)
        mu = np.vdot(product, derivative) / energy
        weights = factor * np.stack((coeff, derivative-mu*coeff))
        fields = (weights @ self.basis).reshape(2, *self.lens.shape)
        return fields[0], fields[1]


class InterpolatedPupil:
    """Cubic Hermite interpolation in a at fixed z, with fixed-power projection.

    Only the current interval and its neighboring knot are retained. The
    per-pixel basis consists of exact complex fields and width derivatives at
    the two bounding knots. Its real Gram matrix gives the normalization and
    its derivative without another pass over the full field.
    """
    def __init__(self, lens, spacing):
        if not np.isfinite(spacing) or spacing <= 0:
            raise ValueError("Expected positive finite table spacing")
        self.lens = lens
        self.spacing = spacing
        self.index = self.basis = self.gram = None
        self.spare_index = self.spare = None

    def _knot(self, index):
        if index == self.spare_index:
            return self.spare
        if self.index is not None and index in (self.index, self.index + 1):
            start = 2 * (index - self.index)
            return self.basis[start:start + 2]
        field, (tangent,) = self.lens.field(index*self.spacing, derivatives=True, width_only=True)
        return (np.ascontiguousarray(field).ravel().view(float),
                np.ascontiguousarray(tangent).ravel().view(float))

    def _load(self, index):
        left, right = self._knot(index), self._knot(index + 1)
        if self.index is not None and abs(self.index - index) == 1:
            self.spare_index = self.index if index > self.index else self.index + 1
            start = 2 * (self.spare_index - self.index)
            self.spare = self.basis[start:start + 2].copy()
        else:
            self.spare_index = self.spare = None
        self.basis = np.stack((left[0],left[1],right[0],right[1]))
        self.gram = self.basis @ self.basis.T
        self.index = index

    def field(self, a):
        """Return normalized interpolated field and its derivative with respect to a."""
        if not np.isfinite(a) or a < 0:
            raise ValueError("Expected a finite nonnegative illumination parameter")
        h = self.spacing
        index = int(np.floor(a / h))
        if index != self.index:
            self._load(index)
        u = a/h-index
        # Cubic Hermite basis for (left field, left tangent, right field, right tangent).
        b = np.array([(1 + 2*u)*(1-u)**2, h*u*(1-u)**2, u*u*(3-2*u), h*u*u*(u-1)])
        db = np.array([6*u*(u-1)/h, (1-u)*(1-3*u), 6*u*(1-u)/h, u*(3*u-2)])
        projected = self.gram @ b
        energy = b @ projected
        if not np.isfinite(energy) or energy <= 0:
            raise FloatingPointError("Invalid interpolated probe power")
        scale = np.sqrt(self.lens.power/energy)
        weights = scale * np.stack((b, db-b*(db @ projected/energy)))
        values = (weights @ self.basis).view(np.complex128).reshape(2, *self.lens.shape)
        return values[0], values[1]
