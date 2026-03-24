"""
Main entry point for CellBox training.
"""
import cellbox
import os
import numpy as np
import pandas as pd
import jax
import shutil
import argparse
import json

parser = argparse.ArgumentParser(description='CellBox main script')
parser.add_argument('-config', '--experiment_config_path', required=True,
                    type=str, help="Path of experiment config")
parser.add_argument('-i', '--working_index', default=0, type=int)
parser.add_argument('-drug', '--drug_index', required=False, type=int)
master_args = parser.parse_args()


def set_seed(in_seed):
    """Sets random seeds for numpy and returns a JAX PRNG key."""
    int_seed = int(in_seed)
    np.random.seed(int_seed)
    return jax.random.PRNGKey(int_seed)


def prepare_workdir(in_cfg):
    """Creates the working directory for each experiment."""
    # Read Data
    in_cfg.root_dir = os.getcwd()
    in_cfg.node_index = pd.read_csv(
        in_cfg.node_index_file, header=None, names=None) \
        if hasattr(in_cfg, 'node_index_file') \
        else pd.DataFrame(np.arange(in_cfg.n_x))

    # Create Output Folder
    experiment_path = 'results/{}_{}'.format(in_cfg.experiment_id, md5)
    os.makedirs(experiment_path, exist_ok=True)
    out_cfg = {k: v for k, v in vars(in_cfg).items()
               if not isinstance(v, pd.DataFrame)}
    os.chdir(experiment_path)
    json.dump(out_cfg, open('config.json', 'w'), indent=4, default=str)

    if "leave one out" in in_cfg.experiment_type:
        try:
            in_cfg.model_prefix = '{}_{}'.format(
                in_cfg.model_prefix, in_cfg.drug_index)
        except Exception('Drug index not specified') as e:
            raise e

    in_cfg.working_index = in_cfg.model_prefix + "_" + \
        str(working_index).zfill(3)

    shutil.rmtree(in_cfg.working_index, ignore_errors=True)
    os.makedirs(in_cfg.working_index)
    os.chdir(in_cfg.working_index)

    with open("record_eval.csv", 'w') as f:
        f.write("epoch,iter,train_loss,valid_loss,train_mse,"
                "valid_mse,test_mse,time_elapsed\n")

    print('Working directory is ready at {}.'.format(experiment_path))
    return 0


if __name__ == '__main__':
    # Launching experiment
    working_index = master_args.working_index
    cfg = cellbox.config.Config(master_args.experiment_config_path)
    cfg.ckpt_path_full = os.path.join('./', cfg.ckpt_name)
    md5 = cellbox.utils.md5(cfg)
    cfg.drug_index = master_args.drug_index \
        if hasattr(master_args, "drug_index") else None
    cfg.seed = working_index + cfg.seed \
        if hasattr(cfg, "seed") else working_index + 1000
    key = set_seed(cfg.seed)
    print(vars(cfg))

    prepare_workdir(cfg)
    logger = cellbox.utils.TimeLogger(time_logger_step=1, hierachy=3)

    params = None
    for i, stage in enumerate(cfg.stages):
        key, init_key = jax.random.split(key)
        np.random.seed(cfg.seed)
        cfg = cellbox.dataset.factory(cfg)
        logger.log("Training on stage {}/{} ...".format(
            i + 1, len(cfg.stages)))
        cfg.sub_stages = stage['sub_stages']
        cfg.n_T = stage['nT']

        # Initialize or carry over params
        if params is None:
            params = cellbox.model.init_params(cfg, init_key)
        else:
            try:
                params = cellbox.train.load_params('./' + cfg.ckpt_name)
            except FileNotFoundError:
                pass  # keep current params

        params = cellbox.train.train_model(params, cfg, cfg.dataset)
