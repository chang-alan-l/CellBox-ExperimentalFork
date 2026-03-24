"""
Model definitions using JAX.

Defines parameter initialization and forward pass functions for
CellBox, LinReg, and NN models.
"""

import jax
import jax.numpy as jnp
import numpy as np
import cellbox.kernel as kernel


def compute_W_mask(n_x, n_protein_nodes, n_activity_nodes):
    """Compute the constraint mask for the interaction matrix W.

    Constraints:
        - No self-regulation (diagonal = 0)
        - Drug nodes (>= n_activity_nodes) receive no input
        - Phenotypic nodes (n_protein_nodes:n_activity_nodes) have no outgoing edges
        - No direct drug -> phenotype connections
    """
    W_mask = np.ones((n_x, n_x), dtype=np.float32)
    np.fill_diagonal(W_mask, 0.0)
    W_mask[n_activity_nodes:, :] = 0.0
    W_mask[:, n_protein_nodes:n_activity_nodes] = 0.0
    W_mask[n_protein_nodes:n_activity_nodes, n_activity_nodes:] = 0.0
    return jnp.array(W_mask)


def compute_dxdt_mask(n_x, n_activity_nodes, pert_form):
    """Compute the derivative mask based on perturbation form.

    For 'by u': all nodes evolve (mask = 1).
    For 'fix x': only activity nodes evolve; drug nodes are fixed.
    """
    if pert_form == 'by u':
        return jnp.ones(n_x)
    else:  # 'fix x'
        return jnp.concatenate([
            jnp.ones(n_activity_nodes),
            jnp.zeros(n_x - n_activity_nodes)
        ])


def init_params(args, key):
    """Initialize model parameters.

    Args:
        args: Config object with model type and dimensions.
        key: JAX PRNG key.

    Returns:
        params dict (a JAX pytree).
    """
    if args.model == 'CellBox':
        return _init_cellbox_params(args, key)
    elif args.model == 'LinReg':
        return _init_linreg_params(args, key)
    elif args.model == 'NN':
        return _init_nn_params(args, key)
    else:
        raise ValueError(f"Unknown model: {args.model}")


def _init_cellbox_params(args, key):
    """Initialize CellBox Hopfield network parameters."""
    n_x = args.n_x
    key_w, key = jax.random.split(key)
    params = {
        'W_raw': 0.01 * jax.random.normal(key_w, (n_x, n_x)),
        'eps_raw': jnp.ones(n_x),
        'alpha_raw': jnp.ones(n_x),
    }
    if args.envelope == 2:
        params['psi_raw'] = jnp.ones(n_x)
    return params


def _init_linreg_params(args, key):
    """Initialize linear regression parameters."""
    n_x = args.n_x
    key_w, key_b = jax.random.split(key)
    return {
        'W_raw': 0.01 * jax.random.normal(key_w, (n_x, n_x)),
        'b': 0.01 * jax.random.normal(key_b, (n_x,)),
    }


def _init_nn_params(args, key):
    """Initialize neural network parameters."""
    n_x, n_hidden = args.n_x, args.n_hidden
    key_wh, key_bh, key_wo, key_bo = jax.random.split(key, 4)
    return {
        'W_h': 0.01 * jax.random.normal(key_wh, (n_x, n_hidden)),
        'b_h': 0.01 * jax.random.normal(key_bh, (n_hidden,)),
        'W_raw': 0.01 * jax.random.normal(key_wo, (n_hidden, n_x)),
        'b': 0.01 * jax.random.normal(key_bo, (n_x,)),
    }


def make_forward(args):
    """Create a forward function with captured config.

    Returns:
        forward_fn(params, pert) -> yhat [batch_size, n_x]
    """
    if args.model == 'CellBox':
        return _make_cellbox_forward(args)
    elif args.model == 'LinReg':
        return _make_linreg_forward()
    elif args.model == 'NN':
        return _make_nn_forward()
    else:
        raise ValueError(f"Unknown model: {args.model}")


def _make_cellbox_forward(args):
    """Create CellBox forward function with all static config captured."""
    W_mask = compute_W_mask(args.n_x, args.n_protein_nodes, args.n_activity_nodes)
    dxdt_mask = compute_dxdt_mask(args.n_x, args.n_activity_nodes, args.pert_form)
    envelope_fn = kernel.get_envelope(
        args.envelope_form, getattr(args, 'polynomial_k', None))
    solver = kernel.get_ode_solver(args.ode_solver)
    step_controller = kernel.get_step_controller(
        adaptive=getattr(args, 'adaptive', False),
        rtol=getattr(args, 'rtol', 1e-5),
        atol=getattr(args, 'atol', 1e-5),
    )
    envelope_type = args.envelope
    ode_degree = args.ode_degree
    pert_form = args.pert_form
    dT = args.dT
    n_T = args.n_T
    ode_last_steps = args.ode_last_steps

    def forward(params, pert):
        W = params['W_raw'] * W_mask
        eps = jax.nn.softplus(params['eps_raw'])
        alpha = jax.nn.softplus(params['alpha_raw'])
        psi = jax.nn.softplus(params['psi_raw']) if 'psi_raw' in params else None

        vf = kernel.make_vector_field(
            W, eps, alpha, psi, envelope_fn, envelope_type, ode_degree, dxdt_mask
        )

        if pert_form == 'by u':
            y0 = jnp.zeros_like(pert)
        else:  # 'fix x'
            y0 = pert

        _, yhat = kernel.solve_ode(
            vf, solver, step_controller, y0, pert, dT, n_T, ode_last_steps
        )
        return yhat

    return forward


def make_forward_with_metrics(args):
    """Create CellBox forward that also returns convergence metrics.

    Returns:
        fn(params, pert) -> (convergence_metric, yhat)
    """
    W_mask = compute_W_mask(args.n_x, args.n_protein_nodes, args.n_activity_nodes)
    dxdt_mask = compute_dxdt_mask(args.n_x, args.n_activity_nodes, args.pert_form)
    envelope_fn = kernel.get_envelope(
        args.envelope_form, getattr(args, 'polynomial_k', None))
    solver = kernel.get_ode_solver(args.ode_solver)
    step_controller = kernel.get_step_controller(
        adaptive=getattr(args, 'adaptive', False),
        rtol=getattr(args, 'rtol', 1e-5),
        atol=getattr(args, 'atol', 1e-5),
    )
    envelope_type = args.envelope
    ode_degree = args.ode_degree
    pert_form = args.pert_form
    dT = args.dT
    n_T = args.n_T
    ode_last_steps = args.ode_last_steps

    def forward(params, pert):
        W = params['W_raw'] * W_mask
        eps = jax.nn.softplus(params['eps_raw'])
        alpha = jax.nn.softplus(params['alpha_raw'])
        psi = jax.nn.softplus(params['psi_raw']) if 'psi_raw' in params else None

        vf = kernel.make_vector_field(
            W, eps, alpha, psi, envelope_fn, envelope_type, ode_degree, dxdt_mask
        )

        if pert_form == 'by u':
            y0 = jnp.zeros_like(pert)
        else:
            y0 = pert

        return kernel.solve_ode(
            vf, solver, step_controller, y0, pert, dT, n_T, ode_last_steps
        )

    return forward


def _make_linreg_forward():
    """Create linear regression forward function."""
    def forward(params, pert):
        return pert @ params['W_raw'] + params['b']
    return forward


def _make_nn_forward():
    """Create neural network forward function."""
    def forward(params, pert):
        hidden = jnp.tanh(pert @ params['W_h'] + params['b_h'])
        return hidden @ params['W_raw'] + params['b']
    return forward
