"""
Configuration file reader for CellBox.
"""

import json


class Config(object):
    """
    Reads a JSON config file for CellBox model configuration.

    ### Output files
    experiment_id (str): String used for result folder export (default: "Debugging").
    model_prefix (str): Name for each sub-experiment with a specific random seed (default: 'seed').
    ckpt_name (str): Name for checkpoint files (default: "model.npz").
    model (str): Model type. Supported: ["CellBox", "NN", "LinReg"].
    export_verbose (int): Export verbose level [0: no output, 1: params, 2: params+prediction, 3: all].

    ### Input files
    pert_file (str): Path to the perturbation matrix.
    expr_file (str): Path to the cell response matrix.
    sparse_data (bool): Whether to use sparse input data (default: False).
    n_x (int): Number of nodes in the interaction network.
    n_protein_nodes (int): Index of the last protein node.
    n_activity_nodes (int): Index of the last activity node.
    experiment_type (str): Data partition method.
    trainset_ratio (float): (train+valid) : test ratio (default: 0.7).
    validset_ratio (float): train : valid ratio (default: 0.8).
    batchsize (int): Batch size (default: 8).
    add_noise_level (float): Sigma of Gaussian noise for corruption analysis (default: 0).

    ### ODE kernel
    envelope_form (str): Nonlinear envelope function (default: "tanh").
    envelope (int): Envelope type 0/1/2 (default: 0).
    polynomial_k (int): Parameter k for polynomial/hill interactions.
    pert_form (str): Perturbation form, 'by u' or 'fix x' (default: 'by u').
    dT (float): Time step for ODE solver (default: 0.1).
    ode_degree (int): ODE degree 1 or 2 (default: 1).
    ode_solver (str): ODE solver method (default: "heun").
        Supported: ["euler", "midpoint", "heun", "rk4", "tsit5", "dopri5", "dopri8"]
    ode_last_steps (int): Tail steps for convergence metrics (default: 2).
    adaptive (bool): Use adaptive step size control (default: False).
    rtol (float): Relative tolerance for adaptive stepping (default: 1e-5).
    atol (float): Absolute tolerance for adaptive stepping (default: 1e-5).

    ### Training
    seed (int): Random seed (default: working_index + 1000).
    stages (list): List of training stage dicts.
    n_epoch (int): Max epochs per substage.
    n_iter (int): Max iterations per epoch.
    n_iter_buffer (int): Moving window for eval losses (default: 5).
    n_iter_patience (int): Early stopping patience (default: 100).
    weight_loss (str): Loss weighting, "expr" or "None" (default: "None").
    l1lambda (float): L1 regularization strength (default: 0).
    l2lambda (float): L2 regularization strength (default: 0).
    """

    def __init__(self, config_file):
        with open(config_file, "r") as f:
            config_dict = json.load(f)

        self.experiment_id = config_dict.get("experiment_id", "Debugging")
        self.model_prefix = config_dict.get("model_prefix", "seed")
        self.ckpt_name = config_dict.get("ckpt_name", "model.npz")
        self.export_verbose = config_dict.get("export_verbose", 2)

        self.experiment_type = config_dict.get("experiment_type", "random partition")
        assert self.experiment_type in [
            "random partition", "random partition with replicates",
            "leave one out (w/o single)", "leave one out (w/ single)",
            "single to combo", "full data"
        ], f"Unsupported experiment type: {self.experiment_type}"

        self.sparse_data = config_dict.get("sparse_data", False)
        self.batchsize = config_dict.get("batchsize", 8)
        self.trainset_ratio = config_dict.get("trainset_ratio", 0.7)
        self.validset_ratio = config_dict.get("validset_ratio", 0.8)
        self.n_batches_eval = config_dict.get("n_batches_eval", None)
        self.add_noise_level = config_dict.get("add_noise_level", 0)
        self.dT = config_dict.get("dT", 0.1)

        self.ode_solver = config_dict.get("ode_solver", "heun")
        assert self.ode_solver in [
            "heun", "euler", "rk4", "midpoint", "tsit5", "dopri5", "dopri8"
        ], f"Unsupported ODE solver: {self.ode_solver}"

        self.envelope_form = config_dict.get("envelope_form", "tanh")
        assert self.envelope_form in [
            "tanh", "polynomial", "hill", "linear", "clip linear"
        ], f"Unsupported envelope form: {self.envelope_form}"

        self.envelope = config_dict.get("envelope", 0)
        assert self.envelope in [0, 1, 2], "envelope must be 0, 1, or 2"
        self.pert_form = config_dict.get("pert_form", "by u")
        assert self.pert_form in ["by u", "fix x"], "pert_form must be 'by u' or 'fix x'"
        self.ode_degree = config_dict.get("ode_degree", 1)
        assert self.ode_degree in [1, 2], "ode_degree must be 1 or 2"
        self.ode_last_steps = config_dict.get("ode_last_steps", 2)

        # Adaptive ODE stepping
        self.adaptive = config_dict.get("adaptive", False)
        self.rtol = config_dict.get("rtol", 1e-5)
        self.atol = config_dict.get("atol", 1e-5)

        self.n_epoch = config_dict.get("n_epoch", 10000)
        self.n_iter = config_dict.get("n_iter", 10000)
        self.n_iter_buffer = config_dict.get("n_iter_buffer", 5)
        self.n_iter_patience = config_dict.get("n_iter_patience", 100)
        self.weight_loss = config_dict.get("weight_loss", "None")
        assert self.weight_loss in ["expr", "None"], "weight_loss must be 'expr' or 'None'"
        self.l1lambda = config_dict.get("l1lambda", 0)
        self.l2lambda = config_dict.get("l2lambda", 0)

        # Load remaining config keys as attributes
        self.__dict__.update(config_dict)
