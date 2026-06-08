"""
Stiefel Manifold Operations for Riemannian Chirplet Pursuit.

This module implements the geometric operations on the Stiefel manifold
St(N, p) = {X in C^{N x p} : X^H X = I_p} required for Riemannian
optimization. For chirplet decomposition, we use St(N, 1) which is 
isomorphic to the complex unit sphere S^{2N-1}.

All operations are implemented in NumPy (the paper used MATLAB).

References:
    [1] Edelman et al., "The geometry of algorithms with orthogonality 
        constraints," SIAM J. Matrix Anal. Appl., 1998.
    [2] Absil et al., "Optimization Algorithms on Matrix Manifolds," 
        Princeton Univ. Press, 2009.
    [3] Boumal, "An Introduction to Optimization on Smooth Manifolds," 
        Cambridge Univ. Press, 2023.
"""

import numpy as np
from typing import Optional


class StiefelManifold:
    """Product Stiefel manifold St(N, 1)^K for chirplet decomposition.
    
    The product manifold M = St(N, 1)^K consists of K copies of the
    Stiefel manifold St(N, 1), where each point U = [u_1, ..., u_K]
    represents K unit-norm vectors in C^N (chirplet atoms).
    
    Attributes:
        N: Signal dimension (ambient space).
        K: Number of components (product factor count).
        dim: Dimension of the manifold = 2*N*K - K (real degrees of freedom).
    """
    
    def __init__(self, N: int, K: int):
        """Initialize the product Stiefel manifold.
        
        Args:
            N: Signal length (dimension of ambient space).
            K: Number of chirplet components.
        """
        self.N = N
        self.K = K
        self.dim = 2 * N * K - K
    
    def proj_tangent(self, U: np.ndarray, xi: np.ndarray) -> np.ndarray:
        """Project a vector onto the tangent space at U.
        
        For St(N,1), the tangent space at u is:
            T_u St(N,1) = {(I - u u^H) xi : xi in C^N}
        
        For the product manifold, we apply this component-wise.
        
        Args:
            U: Complex array of shape (N, K), each column is a unit-norm atom.
            xi: Complex array of shape (N, K), the vector to project.
            
        Returns:
            Projection of xi onto T_U M, same shape as xi.
        """
        inner = np.sum(np.conj(U) * xi, axis=0, keepdims=True)
        return xi - U * inner
    
    def proj_normal(self, U: np.ndarray, eta: np.ndarray) -> np.ndarray:
        """Project onto the normal space at U.
        
        Args:
            U: Complex array of shape (N, K).
            eta: Complex array of shape (N, K).
            
        Returns:
            Normal component of eta.
        """
        inner = np.sum(np.conj(U) * eta, axis=0, keepdims=True)
        return U * inner
    
    def inner_product(self, U: np.ndarray, xi: np.ndarray, 
                      eta: np.ndarray) -> float:
        """Riemannian inner product on the tangent space at U.
        
        Args:
            U: Point on the manifold (N, K).
            xi, eta: Tangent vectors at U (N, K each).
            
        Returns:
            Real-valued inner product <xi, eta>_U.
        """
        return float(np.real(np.sum(np.conj(xi) * eta)))
    
    def norm(self, U: np.ndarray, xi: np.ndarray) -> float:
        """Riemannian norm of a tangent vector.
        
        Args:
            U: Point on the manifold.
            xi: Tangent vector.
            
        Returns:
            Norm ||xi||_U.
        """
        return np.sqrt(self.inner_product(U, xi, xi))
    
    def distance(self, U1: np.ndarray, U2: np.ndarray) -> float:
        """Geodesic distance between two points on the manifold.
        
        For St(N,1) ~ S^{2N-1}, the geodesic distance is:
            dist(u1, u2) = arccos(|<u1, u2>|) (clipped to [0, pi]).
        
        Args:
            U1, U2: Points on the manifold (N, K each).
            
        Returns:
            Geodesic distance.
        """
        inners = np.real(np.sum(np.conj(U1) * U2, axis=0))
        inners = np.clip(np.abs(inners), 0.0, 1.0)
        dists = np.arccos(inners)
        return float(np.sqrt(np.mean(dists ** 2)))
    
    def random_point(self, seed: Optional[int] = None) -> np.ndarray:
        """Generate a random point on the manifold (uniform distribution).
        
        Args:
            seed: Random seed.
            
        Returns:
            Random point U on M (N, K), each column has unit norm.
        """
        rng = np.random.default_rng(seed)
        real_part = rng.standard_normal((self.N, self.K))
        imag_part = rng.standard_normal((self.N, self.K))
        U = real_part + 1j * imag_part
        norms = np.sqrt(np.sum(np.abs(U)**2, axis=0, keepdims=True))
        return U / np.maximum(norms, 1e-12)
    
    def random_tangent(self, U: np.ndarray, seed: Optional[int] = None) -> np.ndarray:
        """Generate a random tangent vector at U.
        
        Args:
            U: Point on the manifold.
            seed: Random seed.
            
        Returns:
            Random tangent vector at U.
        """
        rng = np.random.default_rng(seed)
        xi = rng.standard_normal((self.N, self.K)) + 1j * rng.standard_normal((self.N, self.K))
        return self.proj_tangent(U, xi)
    
    def check_point(self, U: np.ndarray, tol: float = 1e-6) -> bool:
        """Check if U is a valid point on the manifold.
        
        Args:
            U: Array to check.
            tol: Tolerance for constraint violation.
            
        Returns:
            True if U is on the manifold.
        """
        norms = np.sqrt(np.sum(np.abs(U)**2, axis=0))
        return bool(np.all(np.abs(norms - 1.0) < tol))
    
    def check_tangent(self, U: np.ndarray, xi: np.ndarray, 
                      tol: float = 1e-6) -> bool:
        """Check if xi is a valid tangent vector at U.
        
        Args:
            U: Point on the manifold.
            xi: Vector to check.
            tol: Tolerance.
            
        Returns:
            True if xi is in the tangent space.
        """
        inners = np.real(np.sum(np.conj(U) * xi, axis=0))
        return bool(np.all(np.abs(inners) < tol))


def polar_retraction(U: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """Polar retraction on the Stiefel manifold.
    
    For St(N, 1): Retr_u(xi) = (u + xi) / ||u + xi||
    
    Args:
        U: Current point on St(N, 1)^K, shape (N, K).
        xi: Tangent vector at U, shape (N, K).
        
    Returns:
        Retracted point on the manifold, shape (N, K).
    """
    Y = U + xi
    norms = np.sqrt(np.sum(np.abs(Y)**2, axis=0, keepdims=True))
    return Y / np.maximum(norms, 1e-12)


def exponential_map(U: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """Exponential map on St(N, 1)^K (unit sphere).
    
    For the sphere: Exp_u(xi) = cos(||xi||) * u + sin(||xi||) * xi / ||xi||
    
    Args:
        U: Current point, shape (N, K).
        xi: Tangent vector, shape (N, K).
        
    Returns:
        Point on the manifold reached by geodesic.
    """
    norms = np.sqrt(np.sum(np.abs(xi)**2, axis=0, keepdims=True))
    cos_term = np.cos(norms)
    sin_term = np.sin(norms)
    xi_direction = np.where(norms > 1e-10, xi / norms, 0.0)
    return cos_term * U + sin_term * xi_direction


def riemannian_gradient(manifold: StiefelManifold, U: np.ndarray, 
                        euclidean_grad: np.ndarray) -> np.ndarray:
    """Compute the Riemannian gradient from the Euclidean gradient.
    
    Args:
        manifold: The Stiefel manifold object.
        U: Current point on the manifold.
        euclidean_grad: Euclidean gradient at U.
        
    Returns:
        Riemannian gradient (tangent vector).
    """
    return manifold.proj_tangent(U, euclidean_grad)


def line_search_armijo(U: np.ndarray, xi: np.ndarray, 
                       f_func, grad: np.ndarray,
                       alpha: float = 1.0, c: float = 0.5, 
                       tau: float = 0.5, max_iter: int = 20) -> float:
    """Backtracking line search satisfying Armijo condition.
    
    Args:
        U: Current point.
        xi: Search direction.
        f_func: Objective function.
        grad: Riemannian gradient at U.
        alpha: Initial step size.
        c: Armijo constant.
        tau: Backtracking factor.
        max_iter: Maximum backtracking iterations.
        
    Returns:
        Step size eta satisfying Armijo condition.
    """
    f_U = f_func(U)
    grad_sqnorm = float(np.real(np.sum(np.conj(grad) * grad)))
    
    eta = alpha
    for _ in range(max_iter):
        U_new = polar_retraction(U, eta * xi)
        f_new = f_func(U_new)
        if f_new <= f_U - c * eta * grad_sqnorm:
            return eta
        eta *= tau
    
    return eta
