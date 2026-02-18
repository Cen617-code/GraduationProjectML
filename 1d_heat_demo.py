"""
Level 1: 1D Heat Equation Demo
Equation: du/dt = alpha * d^2u/dx^2
Domain: x in [-1, 1], t in [0, 1]
BC: u(-1, t) = u(1, t) = 0
IC: u(x, 0) = sin(pi * x)
Exact solution: u(x, t) = exp(-pi^2 * alpha * t) * sin(pi * x)
"""

import deepxde as dde
import numpy as np
import matplotlib.pyplot as plt

def heat_eq_exact_solution(x, t):
    """
    Returns the exact solution for the given x and t (for validation).
    """
    alpha = 0.5 # Thermal diffusivity
    return np.exp(-(np.pi**2) * alpha * t) * np.sin(np.pi * x)

def gen_exact_solution():
    """
    Generates exact solution data for plotting.
    """
    def func(x):
        return heat_eq_exact_solution(x[:, 0:1], x[:, 1:2])
    return func

def pde(x, y):
    """
    Defines the residual of the heat equation.
    x: input (x, t)
    y: output (T)
    """
    alpha = 0.5
    dy_t = dde.grad.jacobian(y, x, i=0, j=1)
    dy_xx = dde.grad.hessian(y, x, i=0, j=0)
    return dy_t - alpha * dy_xx

def main():
    # 1. Geometry and Time Domain
    geom = dde.geometry.Interval(-1, 1)
    timedomain = dde.geometry.TimeDomain(0, 1)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    # 2. Boundary and Initial Conditions
    bc = dde.icbc.DirichletBC(geomtime, lambda x: 0, lambda _, on_boundary: on_boundary)
    ic = dde.icbc.IC(geomtime, lambda x: np.sin(np.pi * x[:, 0:1]), lambda _, on_initial: on_initial)

    data = dde.data.TimePDE(
        geomtime,
        pde,
        [bc, ic],
        num_domain=2000,
        num_boundary=100,
        num_initial=100,
        solution=gen_exact_solution(), # For computing L2 error
        num_test=1000,
    )

    # 3. Neural Network
    net = dde.nn.FNN([2] + [20] * 3 + [1], "tanh", "Glorot normal")
    model = dde.Model(data, net)

    # 4. Training
    model.compile("adam", lr=1e-3, metrics=["l2 relative error"])
    losshistory, train_state = model.train(iterations=2000) # Quick training for demo
    
    # 5. Review & Plot
    dde.saveplot(losshistory, train_state, issave=True, isplot=True)
    
    print("✅ Level 1 Demo Completed! Check the generated plots.")

if __name__ == "__main__":
    main()
