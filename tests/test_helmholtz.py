#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Dec 20 15:39:09 2025

@author: montanelli
"""
import numpy as np
import pytest
from spectra.helmholtz.helmholtz import HelmholtzDirichlet
from spectra.geometry import Kite, Circle, Ellipse
from spectra.helmholtz.exact import near_field_exact_dirichlet, far_field_exact_dirichlet
from spectra.helmholtz.incidence import PlaneWave, PointSource

# %% Dirichlet tests:
    
@pytest.mark.parametrize("CurveClass", [Circle, Ellipse, Kite])
def test_dirichlet_ffp_shape(CurveClass):
    curve = CurveClass()
    N = 200
    k = 5.0
    mu = np.array([1, 2])
    incident = PlaneWave(k=2*np.pi, angle=mu)
    theta = np.linspace(0, 2*np.pi, 100)
    
    problem = HelmholtzDirichlet(curve, k, N)
    phi = problem.solve(incident)
    ffp = problem.far_field(phi, theta)
    
    assert phi.shape == (N, len(mu))
    assert ffp.shape == (len(theta), len(mu))

def test_dirichlet_ffp_exact_planewave():
    
    # Test tolerance
    tol = 1e-10
    
    # Obstacle
    radius = 1.0
    center = 0.0 + 0.0j
    curve = Circle(radius=radius, center=center)
    
    # Parameters
    N = 200 # quad size
    k = 2 * np.pi # wavenumber
    
    # Evaluation points
    theta = np.linspace(0, 2*np.pi, 100)
    
    # Incident wave
    mu = np.array([0.0, np.pi/4])
    incident = PlaneWave(k=2*np.pi, angle=mu)
    
    # BEM solution
    problem = HelmholtzDirichlet(curve, k, N)
    phi = problem.solve(incident)
    ffp_bem = problem.far_field(phi, theta)
    
    # Exact solution
    ffp_exact = far_field_exact_dirichlet(c=center, r=radius, k=k, theta=theta, mu=mu)
    
    # Compare relative error for each incidence
    for j in range(len(mu)):
        rel_error = np.linalg.norm(ffp_bem[:, j] - ffp_exact[:, j]) / np.linalg.norm(ffp_exact[:, j])
        print(f"Relative error incidence {j}: {rel_error}")
        assert rel_error < tol