"""
Training loop using JAX and optax.
"""

import os
import glob
import time
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
import optax
import cellbox
from cellbox.utils import TimeLogger


def make_train_step(forward_fn, W_mask, weight_loss, optimizer):
    """Create a JIT-compiled training step function.

    Args:
        forward_fn: forward(params, pert) -> yhat
        W_mask: Weight constraint mask for regularization.
        weight_loss: 'expr' or 'None'.
        optimizer: optax optimizer instance.

    Returns:
        step_fn(params, opt_state, pert, expr, l1, l2) -> (params, opt_state, loss, mse)
    """
    @jax.jit
    def step(params, opt_state, pert_batch, expr_batch, l1_lambda, l2_lambda):
        def loss_fn(params):
            yhat = forward_fn(params, pert_batch)
            W = params['W_raw'] * W_mask
            if weight_loss == 'expr':
                mse = jnp.mean(jnp.square(expr_batch - yhat) * jnp.abs(expr_batch))
            else:
                mse = jnp.mean(jnp.square(expr_batch - yhat))
            l1_loss = l1_lambda * jnp.sum(jnp.abs(W))
            l2_loss = l2_lambda * jnp.sum(jnp.square(W))
            return mse + l1_loss + l2_loss, mse

        (total_loss, mse), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_opt_state, total_loss, mse

    return step


def make_eval_fn(forward_fn, W_mask, weight_loss):
    """Create a JIT-compiled evaluation function.

    Returns:
        eval_fn(params, pert, expr, l1, l2) -> (loss, mse)
    """
    @jax.jit
    def evaluate(params, pert, expr, l1_lambda, l2_lambda):
        yhat = forward_fn(params, pert)
        W = params['W_raw'] * W_mask
        if weight_loss == 'expr':
            mse = jnp.mean(jnp.square(expr - yhat) * jnp.abs(expr))
        else:
            mse = jnp.mean(jnp.square(expr - yhat))
        l1_loss = l1_lambda * jnp.sum(jnp.abs(W))
        l2_loss = l2_lambda * jnp.sum(jnp.square(W))
        return mse + l1_loss + l2_loss, mse

    return evaluate


def make_predict_fn(forward_fn):
    """Create a JIT-compiled prediction function."""
    @jax.jit
    def predict(params, pert):
        return forward_fn(params, pert)
    return predict


def train_substage(params, args, dataset, key,
                   lr_val, l1_lambda, l2_lambda,
                   n_epoch, n_iter, n_iter_buffer, n_iter_patience):
    """Train one substage with early stopping.

    Args:
        params: Model parameters dict.
        args: Config object.
        dataset: Dataset dict with pert_train, expr_train, etc.
        key: JAX PRNG key.
        lr_val: Learning rate.
        l1_lambda: L1 regularization weight.
        l2_lambda: L2 regularization weight.
        n_epoch: Max number of epochs.
        n_iter: Max number of iterations.
        n_iter_buffer: Moving average window for validation loss.
        n_iter_patience: Early stopping patience.

    Returns:
        Updated params dict.
    """
    stages = glob.glob("*best*.csv")
    try:
        substage_i = 1 + max([int(stage[0]) for stage in stages])
    except Exception:
        substage_i = 1

    # Setup model forward and optimizer
    W_mask = cellbox.model.compute_W_mask(
        args.n_x, args.n_protein_nodes, args.n_activity_nodes)
    forward_fn = cellbox.model.make_forward(args)

    optimizer = optax.adam(lr_val)
    opt_state = optimizer.init(params)

    step_fn = make_train_step(forward_fn, W_mask, args.weight_loss, optimizer)
    eval_fn = make_eval_fn(forward_fn, W_mask, args.weight_loss)
    predict_fn = make_predict_fn(forward_fn)

    tracker = BestModelTracker(args, n_iter_buffer)

    args.logger.log("--------- lr: {}\tl1: {}\tl2: {}".format(
        lr_val, l1_lambda, l2_lambda))

    n_unchanged = 0
    idx_iter = 0
    l1_jnp = jnp.float32(l1_lambda)
    l2_jnp = jnp.float32(l2_lambda)

    for idx_epoch in range(n_epoch):
        if idx_iter > n_iter or n_unchanged > n_iter_patience:
            break

        key, shuffle_key = jax.random.split(key)
        for pert_batch, expr_batch in cellbox.dataset.batch_iterator(
                dataset['pert_train'], dataset['expr_train'],
                args.batchsize, shuffle_key):

            if idx_iter > n_iter or n_unchanged > n_iter_patience:
                break

            t0 = time.perf_counter()

            # Training step
            params, opt_state, loss_train_i, mse_train_i = step_fn(
                params, opt_state, pert_batch, expr_batch, l1_jnp, l2_jnp)

            # Validation loss (full validation set)
            loss_valid_i, mse_valid_i = eval_fn(
                params, dataset['pert_valid'], dataset['expr_valid'],
                l1_jnp, l2_jnp)

            new_loss = tracker.avg_n_iters_loss(float(loss_valid_i))

            if args.export_verbose > 0:
                print(("Substage:{}\tEpoch:{}/{}\tIteration: {}/{}"
                       "\tloss (train):{:1.6f}\tloss (buffer on valid):{:1.6f}"
                       "\tbest:{:1.6f}\tTolerance: {}/{}").format(
                    substage_i, idx_epoch, n_epoch, idx_iter, n_iter,
                    float(loss_train_i), new_loss, tracker.loss_min,
                    n_unchanged, n_iter_patience))

            append_record("record_eval.csv", [
                idx_epoch, idx_iter, float(loss_train_i), float(loss_valid_i),
                float(mse_train_i), float(mse_valid_i), None,
                time.perf_counter() - t0
            ])

            idx_iter += 1
            if new_loss < tracker.loss_min:
                n_unchanged = 0
                tracker.screenshot(
                    params, predict_fn, substage_i, args, dataset,
                    loss_min=new_loss)
            else:
                n_unchanged += 1

    # Final evaluation on validation set
    t0 = time.perf_counter()
    loss_valid_i, mse_valid_i = eval_fn(
        params, dataset['pert_valid'], dataset['expr_valid'], l1_jnp, l2_jnp)
    append_record("record_eval.csv", [
        -1, None, None, float(loss_valid_i), None, float(mse_valid_i),
        None, time.perf_counter() - t0
    ])

    # Final evaluation on test set
    t0 = time.perf_counter()
    loss_test, mse_test = eval_fn(
        params, dataset['pert_test'], dataset['expr_test'], l1_jnp, l2_jnp)
    append_record("record_eval.csv", [
        -1, None, None, None, None, None, float(mse_test),
        time.perf_counter() - t0
    ])

    tracker.save()
    args.logger.log(
        "------------------ Substage {} finished!-------------------".format(
            substage_i))
    save_params(params, './' + args.ckpt_name)

    return params


def train_model(params, args, dataset):
    """Train the model through all substages.

    Args:
        params: Model parameters dict.
        args: Config object with sub_stages list.
        dataset: Dataset dict with pert_train, expr_train, etc.

    Returns:
        Trained params dict.
    """
    args.logger = TimeLogger(time_logger_step=1, hierachy=2)
    key = jax.random.PRNGKey(args.seed)

    for substage in args.sub_stages:
        n_iter_buffer = substage.get('n_iter_buffer', args.n_iter_buffer)
        n_iter = substage.get('n_iter', args.n_iter)
        n_iter_patience = substage.get('n_iter_patience', args.n_iter_patience)
        n_epoch = substage.get('n_epoch', args.n_epoch)
        l1 = substage.get('l1lambda', getattr(args, 'l1lambda', 0))
        l2 = substage.get('l2lambda', getattr(args, 'l2lambda', 0))

        key, train_key = jax.random.split(key)
        params = train_substage(
            params, args, dataset, train_key,
            lr_val=substage['lr_val'],
            l1_lambda=l1, l2_lambda=l2,
            n_epoch=n_epoch, n_iter=n_iter,
            n_iter_buffer=n_iter_buffer, n_iter_patience=n_iter_patience)

    return params


def append_record(filename, contents):
    """Append a row to a CSV log file."""
    with open(filename, 'a') as f:
        for content in contents:
            f.write('{},'.format(content))
        f.write('\n')


def save_params(params, path):
    """Save model parameters to a numpy .npz file."""
    if not path.endswith('.npz'):
        path = path + '.npz'
    np.savez(path, **{k: np.array(v) for k, v in params.items()})


def load_params(path):
    """Load model parameters from a numpy .npz file."""
    if not path.endswith('.npz'):
        path = path + '.npz'
    data = np.load(path)
    return {k: jnp.array(data[k]) for k in data.files}


class BestModelTracker:
    """Tracks the best model during training and saves results to CSV."""

    def __init__(self, args, n_iter_buffer):
        self.loss_min = 1000.0
        self.saved_losses = [self.loss_min]
        self.n_iter_buffer = n_iter_buffer
        self.substage_i = 0
        self.export_verbose = args.export_verbose
        self.results = {}

    def avg_n_iters_loss(self, new_loss):
        """Compute moving average of recent losses."""
        self.saved_losses.append(new_loss)
        self.saved_losses = self.saved_losses[-self.n_iter_buffer:]
        return sum(self.saved_losses) / len(self.saved_losses)

    def screenshot(self, params, predict_fn, substage_i, args, dataset,
                   loss_min):
        """Save a snapshot of the best model."""
        self.substage_i = substage_i
        self.loss_min = loss_min
        node_index = dataset['node_index']

        if self.export_verbose > 0:
            self.results = {}
            W_mask = cellbox.model.compute_W_mask(
                args.n_x, args.n_protein_nodes, args.n_activity_nodes)
            W = np.array(params['W_raw'] * W_mask)
            eps = np.array(jax.nn.softplus(params['eps_raw']))
            alpha = np.array(jax.nn.softplus(params['alpha_raw']))

            try:
                self.results['W'] = pd.DataFrame(W, index=node_index[0])
            except Exception:
                self.results['W'] = pd.DataFrame(W)
            self.results['eps'] = pd.DataFrame(eps)
            self.results['alpha'] = pd.DataFrame(alpha)

            if 'psi_raw' in params:
                psi = np.array(jax.nn.softplus(params['psi_raw']))
                self.results['psi'] = pd.DataFrame(psi)

        if self.export_verbose > 1 or self.export_verbose == -1:
            y_hat = np.array(predict_fn(params, dataset['pert_test']))
            try:
                self.results['y_hat'] = pd.DataFrame(
                    y_hat, columns=node_index[0])
            except Exception:
                self.results['y_hat'] = pd.DataFrame(y_hat)

    def save(self):
        """Export the best model metadata to CSV files."""
        for file in glob.glob(str(self.substage_i) + "_best.*.csv"):
            os.remove(file)
        for key in self.results:
            self.results[key].to_csv(
                "{}_best.{}.loss.{}.csv".format(
                    self.substage_i, key, self.loss_min))
