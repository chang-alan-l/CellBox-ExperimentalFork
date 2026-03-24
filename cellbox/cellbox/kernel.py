"""
ODE formulations using JAX and diffrax.

Defines envelope functions, ODE solvers, vector fields, and the ODE integration
routine using diffrax.diffeqsolve.
"""

import jax
import jax.numpy as jnp
import diffrax


def get_envelope(envelope_form, polynomial_k=None):
    """Returns the envelope (nonlinear activation) function.

    Args:
        envelope_form: One of 'tanh', 'polynomial', 'hill', 'linear', 'clip linear'.
        polynomial_k: The k parameter for polynomial/hill envelopes.

    Returns:
        A function f(x) -> x with the chosen nonlinearity.
    """
    if envelope_form == 'tanh':
        return jnp.tanh
    elif envelope_form == 'polynomial':
        k = polynomial_k
        assert k is not None and k > 1, "Polynomial k must be > 1"
        if k % 2 == 1:
            return lambda x: x ** k / (1 + jnp.abs(x) ** k)
        else:
            return lambda x: x ** k / (1 + x ** k) * jnp.sign(x)
    elif envelope_form == 'hill':
        k = polynomial_k
        assert k is not None and k > 1, "Hill k must be > 1"
        return lambda x: 2 * (1 - 1 / (1 + jax.nn.relu(x + 1) ** k)) - 1
    elif envelope_form == 'linear':
        return lambda x: x
    elif envelope_form == 'clip linear':
        return lambda x: jnp.clip(x, -1, 1)
    else:
        raise ValueError(f"Unknown envelope form: {envelope_form}. "
                         "Choose from [tanh, polynomial, hill, linear, clip linear]")


def get_ode_solver(solver_name):
    """Returns a diffrax ODE solver instance.

    Args:
        solver_name: One of 'euler', 'heun', 'midpoint', 'rk4', 'tsit5', 'dopri5', 'dopri8'.

    Returns:
        A diffrax AbstractSolver instance.
    """
    solvers = {
        'euler': diffrax.Euler,
        'heun': diffrax.Heun,
        'midpoint': diffrax.Midpoint,
        'tsit5': diffrax.Tsit5,
        'dopri5': diffrax.Dopri5,
        'dopri8': diffrax.Dopri8,
    }
    # Classical RK4 is not in diffrax; Dopri5 is a higher-order alternative
    if solver_name == 'rk4':
        return diffrax.Dopri5()
    if solver_name not in solvers:
        raise ValueError(f"Unknown ODE solver: {solver_name}. "
                         f"Choose from {list(solvers.keys()) + ['rk4']}")
    return solvers[solver_name]()


def get_step_controller(adaptive=False, rtol=1e-5, atol=1e-5):
    """Returns a diffrax step size controller.

    Args:
        adaptive: If True, use PID adaptive step control. Otherwise fixed steps.
        rtol: Relative tolerance (for adaptive only).
        atol: Absolute tolerance (for adaptive only).
    """
    if adaptive:
        return diffrax.PIDController(rtol=rtol, atol=atol)
    return diffrax.ConstantStepSize()


def make_vector_field(W, eps, alpha, psi, envelope_fn, envelope_type,
                      ode_degree, dxdt_mask):
    """Creates the CellBox ODE vector field for diffrax.

    The returned function computes dx/dt for a single sample.

    Args:
        W: Masked interaction matrix [n_x, n_x].
        eps: Gain parameter [n_x] (already softplus-transformed).
        alpha: Decay parameter [n_x] (already softplus-transformed).
        psi: Perturbation gain [n_x] or None (only for envelope_type==2).
        envelope_fn: Nonlinear envelope function.
        envelope_type: 0, 1, or 2 -- determines how perturbation enters the ODE.
        ode_degree: 1 or 2 -- determines the weighted sum formulation.
        dxdt_mask: Binary mask [n_x] zeroing derivatives for fixed nodes.

    Returns:
        vector_field(t, y, pert) suitable for diffrax.ODETerm.
    """
    if ode_degree == 2:
        W_col_sum = jnp.sum(W, axis=1)

    def vector_field(t, y, pert):
        Wx = W @ y
        if ode_degree == 2:
            Wx = Wx + W_col_sum * y

        if envelope_type == 0:
            # dx/dt = eps * phi(Wx + u) - alpha * x
            dxdt = eps * envelope_fn(Wx + pert) - alpha * y
        elif envelope_type == 1:
            # dx/dt = eps * (phi(Wx) + u) - alpha * x
            dxdt = eps * (envelope_fn(Wx) + pert) - alpha * y
        elif envelope_type == 2:
            # dx/dt = eps * phi(Wx) + psi * u - alpha * x
            dxdt = eps * envelope_fn(Wx) + psi * pert - alpha * y
        else:
            raise ValueError(f"Unknown envelope type: {envelope_type}")

        return dxdt * dxdt_mask

    return vector_field


def solve_ode(vector_field, solver, step_controller, y0_batch, mu_batch,
              dT, n_T, ode_last_steps):
    """Solve the CellBox ODE system for a batch using diffrax.

    Args:
        vector_field: f(t, y, pert) -> dy/dt for a single sample.
        solver: diffrax solver instance.
        step_controller: diffrax step size controller.
        y0_batch: Initial conditions [batch_size, n_x].
        mu_batch: Perturbations [batch_size, n_x].
        dT: Time step size.
        n_T: Number of time steps.
        ode_last_steps: Number of final steps for convergence metrics.

    Returns:
        (convergence_metric, yhat) where:
            convergence_metric: [batch_size, 3*n_x] (mean, sd, dxdt of tail)
            yhat: [batch_size, n_x] (final state prediction)
    """
    term = diffrax.ODETerm(vector_field)
    t0 = 0.0
    t1 = dT * n_T
    ts = jnp.linspace(dT, t1, n_T)
    saveat = diffrax.SaveAt(ts=ts)
    max_steps = max(4096, 2 * n_T)

    def solve_single(y0_i, mu_i):
        sol = diffrax.diffeqsolve(
            term, solver, t0, t1, dT, y0_i,
            args=mu_i,
            saveat=saveat,
            stepsize_controller=step_controller,
            max_steps=max_steps,
        )
        return sol.ys  # [n_T, n_x]

    ys = jax.vmap(solve_single)(y0_batch, mu_batch)  # [batch, n_T, n_x]

    # Convergence metrics from last steps
    ys_tail = ys[:, -ode_last_steps:]  # [batch, ode_last_steps, n_x]
    yhat = ys[:, -1]  # [batch, n_x]
    mean = jnp.mean(ys_tail, axis=1)
    sd = jnp.std(ys_tail, axis=1)
    dxdt_vals = jax.vmap(
        lambda y_i, mu_i: vector_field(0.0, y_i, mu_i)
    )(yhat, mu_batch)
    convergence_metric = jnp.concatenate([mean, sd, dxdt_vals], axis=-1)

    return convergence_metric, yhat
