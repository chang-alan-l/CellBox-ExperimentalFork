"""
Data loading and partitioning for CellBox.

Supports random partition, leave-one-drug-out (LOO), single-to-combo (S2C),
and random partition with replicates.
"""

import os
import numpy as np
import pandas as pd
import jax
from scipy import sparse
from typing import Mapping, Any


def factory(cfg):
    """Load and partition the dataset.

    Steps:
        1. Load perturbation and expression matrices.
        2. Optionally add noise.
        3. Partition data based on experiment_type.

    Returns:
        cfg with cfg.dataset populated (numpy arrays).
    """
    # Load data
    if cfg.sparse_data:
        pert_raw = sparse.load_npz(os.path.join(cfg.root_dir, cfg.pert_file))
        expr_raw = sparse.load_npz(os.path.join(cfg.root_dir, cfg.expr_file))
        # Convert sparse to dense numpy for JAX compatibility
        pert_dense = pert_raw.toarray().astype(np.float32)
        expr_dense = expr_raw.toarray().astype(np.float32)
        pert_for_loo = pert_dense
    else:
        cfg.pert = pd.read_csv(
            os.path.join(cfg.root_dir, cfg.pert_file), header=None, dtype=np.float32)
        cfg.expr = pd.read_csv(
            os.path.join(cfg.root_dir, cfg.expr_file), header=None, dtype=np.float32)
        pert_dense = cfg.pert.values
        expr_dense = cfg.expr.values
        pert_for_loo = cfg.pert

    # Compute LOO indices (which drugs are perturbed in each experiment)
    group_df = pd.DataFrame(
        np.where(pert_for_loo != 0), index=['row_id', 'pert_idx']
    ).T.groupby('row_id')
    max_combo_degree = group_df.pert_idx.count().max()
    cfg.loo = pd.DataFrame(group_df.pert_idx.apply(
        lambda x: pad_and_realign(x, max_combo_degree, cfg.n_activity_nodes - 1)
    ).tolist())

    # Add noise
    if cfg.add_noise_level > 0:
        np.random.seed(cfg.seed)
        assert not cfg.sparse_data, "Adding noise to sparse data is not supported"
        noise = np.random.normal(
            loc=0, scale=cfg.add_noise_level, size=expr_dense.shape
        ).astype(np.float32)
        expr_dense = expr_dense + noise

    # Data partition
    if cfg.experiment_type in ('random partition', 'full data'):
        cfg.dataset = random_partition(cfg, pert_dense, expr_dense)
    elif cfg.experiment_type == 'leave one out (w/o single)':
        cfg.dataset = loo(cfg, pert_dense, expr_dense, singles=False)
    elif cfg.experiment_type == 'leave one out (w/ single)':
        cfg.dataset = loo(cfg, pert_dense, expr_dense, singles=True)
    elif cfg.experiment_type == 'single to combo':
        cfg.dataset = s2c(cfg, pert_dense, expr_dense)
    elif cfg.experiment_type == 'random partition with replicates':
        cfg.dataset = random_partition_with_replicates(cfg, pert_dense, expr_dense)

    return cfg


def pad_and_realign(x, length, idx_shift=0):
    """Pad perturbation indices for LOO computation."""
    x = x - idx_shift
    return np.pad(x, (0, length - len(x)), 'constant')


def batch_iterator(pert, expr, batch_size, key=None, shuffle=True):
    """Yield batches of (pert, expr) numpy arrays.

    Args:
        pert: Perturbation matrix [n_samples, n_x].
        expr: Expression matrix [n_samples, n_x].
        batch_size: Number of samples per batch.
        key: JAX PRNG key for shuffling (or None for numpy random).
        shuffle: Whether to shuffle the data.

    Yields:
        (pert_batch, expr_batch) tuples of numpy arrays.
    """
    n = pert.shape[0]
    if shuffle:
        if key is not None:
            perm = np.array(jax.random.permutation(key, n))
        else:
            perm = np.random.permutation(n)
        pert = pert[perm]
        expr = expr[perm]

    # Drop last incomplete batch for consistent JIT shapes
    for i in range(0, n - batch_size + 1, batch_size):
        yield pert[i:i + batch_size], expr[i:i + batch_size]


def random_partition(cfg, pert, expr) -> Mapping[str, Any]:
    """Random dataset partition."""
    nexp = pert.shape[0]
    nvalid = int(nexp * cfg.trainset_ratio)
    ntrain = int(nvalid * cfg.validset_ratio)
    try:
        random_pos = np.genfromtxt('random_pos.csv', defaultfmt='%d').astype(int)
    except Exception:
        random_pos = np.random.choice(range(nexp), nexp, replace=False)
        np.savetxt('random_pos.csv', random_pos, fmt='%d')

    return {
        "node_index": cfg.node_index,
        "pert_full": pert,
        "train_pos": random_pos[:ntrain],
        "valid_pos": random_pos[ntrain:nvalid],
        "test_pos": random_pos[nvalid:],
        "pert_train": pert[random_pos[:ntrain]],
        "pert_valid": pert[random_pos[ntrain:nvalid]],
        "pert_test": pert[random_pos[nvalid:]],
        "expr_train": expr[random_pos[:ntrain]],
        "expr_valid": expr[random_pos[ntrain:nvalid]],
        "expr_test": expr[random_pos[nvalid:]],
    }


def loo(cfg, pert, expr, singles) -> Mapping[str, Any]:
    """Leave-one-drug-out partition."""
    drug_index = int(cfg.drug_index)
    double_idx = cfg.loo.all(axis=1)
    testidx = (cfg.loo == drug_index).any(axis=1)

    if singles:
        testidx = pd.concat([testidx, double_idx], axis=1).all(axis=1)

    testidx = testidx.values
    nexp = pert.shape[0]
    nvalid = nexp - int(testidx.sum())
    ntrain = int(nvalid * cfg.validset_ratio)

    valid_pos = np.random.choice(range(nvalid), nvalid, replace=False)
    return {
        "node_index": cfg.node_index,
        "pert_full": pert,
        "train_pos": valid_pos[:ntrain],
        "valid_pos": valid_pos[ntrain:],
        "test_pos": testidx,
        "pert_train": pert[~testidx][valid_pos[:ntrain]],
        "pert_valid": pert[~testidx][valid_pos[ntrain:]],
        "pert_test": pert[testidx],
        "expr_train": expr[~testidx][valid_pos[:ntrain]],
        "expr_valid": expr[~testidx][valid_pos[ntrain:]],
        "expr_test": expr[testidx],
    }


def s2c(cfg, pert, expr) -> Mapping[str, Any]:
    """Single-to-combo partition."""
    double_idx = cfg.loo.all(axis=1)
    testidx = double_idx.values

    nexp = pert.shape[0]
    nvalid = nexp - int(testidx.sum())
    ntrain = int(nvalid * cfg.validset_ratio)

    valid_pos = np.random.choice(range(nvalid), nvalid, replace=False)
    return {
        "node_index": cfg.node_index,
        "pert_full": pert,
        "train_pos": valid_pos[:ntrain],
        "valid_pos": valid_pos[ntrain:],
        "test_pos": testidx,
        "pert_train": pert[~testidx][valid_pos[:ntrain]],
        "pert_valid": pert[~testidx][valid_pos[ntrain:]],
        "pert_test": pert[testidx],
        "expr_train": expr[~testidx][valid_pos[:ntrain]],
        "expr_valid": expr[~testidx][valid_pos[ntrain:]],
        "expr_test": expr[testidx],
    }


def random_partition_with_replicates(cfg, pert, expr) -> Mapping[str, Any]:
    """Random partition preserving replicates."""
    nexp = len(np.unique(cfg.loo.values, axis=0))
    nvalid = int(nexp * cfg.trainset_ratio)
    ntrain = int(nvalid * cfg.validset_ratio)
    conds_train_idx = np.random.choice(range(nexp), nexp, replace=False)
    pos_train = [idx for idx in range(nexp) if idx in conds_train_idx[:ntrain]]
    pos_valid = [idx for idx in range(nexp) if idx in conds_train_idx[ntrain:nvalid]]
    pos_test = [idx for idx in range(nexp) if idx in conds_train_idx[nvalid:]]

    try:
        random_pos = np.genfromtxt('random_pos.csv', defaultfmt='%d').astype(int)
    except Exception:
        random_pos = np.concatenate([pos_train, pos_valid, pos_test]).astype(int)
        np.savetxt('random_pos.csv', random_pos, fmt='%d')

    return {
        "node_index": cfg.node_index,
        "pert_full": pert,
        "train_pos": random_pos[:ntrain],
        "valid_pos": random_pos[ntrain:nvalid],
        "test_pos": random_pos[nvalid:],
        "pert_train": pert[random_pos[:ntrain]],
        "pert_valid": pert[random_pos[ntrain:nvalid]],
        "pert_test": pert[random_pos[nvalid:]],
        "expr_train": expr[random_pos[:ntrain]],
        "expr_valid": expr[random_pos[ntrain:nvalid]],
        "expr_test": expr[random_pos[nvalid:]],
    }
