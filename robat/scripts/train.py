# %%
import os
import time
import inspect
import logging
import logging.config
from datetime import timedelta
from typing import Tuple, List

import hydra
from hydra.utils import instantiate, get_class
from omegaconf import DictConfig, OmegaConf
from safetensors.torch import load_file

import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from torchinfo import summary

from robat.globals import HYDRA_CONFIG_DIRPATH
from robat.logger import generate_logging_config
from robat.training.compute_metrics_for_train import compute_metrics
from robat.training.postprocess_for_train import get_eval_df, is_compatable_model_config
from robat.training.trainer_base import (
    RoBaTTrainer,
    SaveTopModelCallback
)

# %%
def get_best_model_ckpt(
        cfg: DictConfig,
    ) -> str:
    """
    Get the best model checkpoint based on the evaluation results.
    """
    cfg_from_pretrained = cfg.model.from_pretrained
    eval_df = get_eval_df(cfg_from_pretrained.model_search_dir)
    assert not eval_df.empty, "No evaluation results found in the specified directory."
    ode_layer_check = (
        (cfg.model.model_purpose == "trajectory_prediction") &
        (cfg.model.config.loss_column == "discharge_capacity")
    )
    model_mask = eval_df["model.config"].apply(
        lambda x: is_compatable_model_config(x, cfg.model.config, ode_layer_check=ode_layer_check)
    )
    ds_mask = eval_df["training.ds.refs_to_remove"].apply(
        lambda x: str(cfg.training.ds.refs_to_remove) == x
    )
    mask = model_mask & ds_mask
    eval_df = eval_df[mask].reset_index(drop=True)
    if eval_df.empty:
        raise ValueError("No best model found for the given configuration.")

    if cfg_from_pretrained.greater_is_better:
        best_model_idx = eval_df[f"eval/{cfg_from_pretrained.best_criterion}"].idxmax()
    else:
        best_model_idx = eval_df[f"eval/{cfg_from_pretrained.best_criterion}"].idxmin()
    best_model_dirpath = eval_df.loc[best_model_idx, "dirpath"]

    best_model_ckpt = SaveTopModelCallback.get_model_ckpt(best_model_dirpath)
    return best_model_ckpt

# %%
def compute_knee_pos_weight(
        dataset,
        label_column: str = "knee_label",
        mask_column: str = "knee_mask",
    ) -> float:
    """
    Compute BCEWithLogitsLoss pos_weight from the knee labels, to counteract
    the severe class imbalance (knee-window cycles are a small minority of
    all cycles). `mask_column` entries of True are excluded (censored cells).
    """
    # dataset[column] returns a lazy `Column` object on recent `datasets`
    # versions; dataset[:][column] forces materialization into a real tensor.
    # Narrow to just the two columns needed first -- otherwise dataset[:]
    # would materialize every column (including the large time/voltage/
    # current arrays) into memory just to read these two small ones.
    subset = dataset.select_columns([label_column, mask_column])
    labels = subset[:][label_column] # (num_samples, ode_prediction_len)
    mask = subset[:][mask_column] # (num_samples, ode_prediction_len), True == excluded
    valid = ~mask
    total_pos = (labels[valid] == 1).sum().item()
    total_neg = valid.sum().item() - total_pos
    return total_neg / max(total_pos, 1)

# %%
def build_knee_oversampled_dataloader(
        dataset,
        model_class,
        batch_size: int,
        label_column: str = "knee_label",
    ) -> DataLoader:
    """
    Build a DataLoader that oversamples chunks containing at least one
    knee-window-positive cycle, since such chunks are a small minority.
    Columns are pre-filtered to what `model_class.forward` accepts, mirroring
    what RoBaTTrainer does internally for a plain Dataset input -- this is
    necessary here because passing an already-built DataLoader bypasses that
    filtering (see RoBaTTrainer.__init__).
    """
    model_kwargs = set(inspect.signature(model_class.forward).parameters.keys())
    select_columns = list(model_kwargs & set(dataset.column_names))
    dataset = dataset.select_columns(select_columns)

    # narrow to just label_column for this read -- dataset still keeps all
    # select_columns for the DataLoader returned below, this is only to avoid
    # materializing every model-input column (time/voltage/current) in memory
    labels = dataset.select_columns([label_column])[:][label_column] # (num_samples, ode_prediction_len)
    contains_knee = (labels == 1).any(dim=1) # (num_samples, )
    pos_count = contains_knee.sum().item()
    neg_count = len(contains_knee) - pos_count
    weight_pos, weight_neg = 1.0 / max(pos_count, 1), 1.0 / max(neg_count, 1)
    sample_weights = torch.where(
        contains_knee,
        torch.tensor(weight_pos),
        torch.tensor(weight_neg),
    )
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler)

# %%
@hydra.main(version_base=None, config_path=str(HYDRA_CONFIG_DIRPATH), config_name="default")
def main(cfg: DictConfig) -> None:
    """
    Main function to run the training script.

    Args:
        cfg (DictConfig): Configuration object containing the training parameters.
    """

    hydra_output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    # Log the configuration
    OmegaConf.save(cfg, f"{hydra_output_dir}/config.yaml")

    for logger_name in cfg.logging.logger_names:
        logging_config = generate_logging_config(
            logger_name=logger_name,
            level=cfg.logging.level,
            using_stream_handler=cfg.logging.using_stream_handler,
            using_file_handler=cfg.logging.using_file_handler,
            file_name=cfg.logging.file_name,
        )
        logging.config.dictConfig(logging_config)
    logger = logging.getLogger("robat.scripts.train")
    logger.info(f"Full Configuration:\n{OmegaConf.to_yaml(cfg)}")

    # get the best model checkpoint if needed
    # to avoid loading the best model during repeat training, call best_model outside the for loop
    cfg_from_pretrained = cfg.model.from_pretrained
    if cfg_from_pretrained.from_pretrained and cfg_from_pretrained.pretrained_model_name_or_path == "best":
        pretrained_model_name_or_path = get_best_model_ckpt(cfg)
    elif cfg_from_pretrained.from_pretrained and cfg_from_pretrained.pretrained_model_name_or_path != "best":
        pretrained_model_name_or_path = cfg_from_pretrained.pretrained_model_name_or_path

    # initialize the dataset
    ds = instantiate(cfg.training.ds)
    logger.info(f"Dataset loaded")
    logger.info(str(ds))

    # knee classifier: compute pos_weight once and build an oversampled train
    # dataloader, mirroring how the best-model checkpoint is resolved outside
    # the repeat loop above (same reasoning: do it once, not per repeat)
    model_class = get_class(cfg.model._target_)
    train_dataloader = ds["train"]
    if cfg.model.config.get("use_knee_classifier", False):
        cfg.model.config.knee_pos_weight = compute_knee_pos_weight(ds["train"])
        logger.info(f"Computed knee_pos_weight: {cfg.model.config.knee_pos_weight}")
        train_dataloader = build_knee_oversampled_dataloader(
            ds["train"],
            model_class=model_class,
            batch_size=cfg.training.trainer_args.per_device_train_batch_size,
        )
        logger.info("Built knee-oversampled train dataloader")

    for i in range(cfg.get("repeat", 1)):
        training_output_dir = os.path.join(hydra_output_dir, f"repeat={i+1}")

        logger.info("Starting training script...")
        logger.info(f"training_output_dir: {training_output_dir}")

        # initialize the model
        if not cfg_from_pretrained.from_pretrained:
            logger.info("Loading model from scratch")
            model = instantiate(cfg.model)
        else:
            logger.info(f"Loading model from pretrained path: {pretrained_model_name_or_path}")
            model = model_class(instantiate(cfg.model.config))
            state_dict = load_file(os.path.join(pretrained_model_name_or_path, "model.safetensors"))
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            logger.info(f"Missing keys when loading pretrained weights: {missing}")
            logger.info(f"Unexpected keys when loading pretrained weights: {unexpected}")
        logger.info(f"Model loaded")

        # set training arguments
        trainer_args = instantiate(cfg.training.trainer_args, output_dir=training_output_dir)
        logger.info(f"Trainer arguments: {trainer_args}")

        # set the optimizer and scheduler
        optimizer = instantiate(cfg.training.optimizer, params=model.parameters())
        lr_scheduler = instantiate(cfg.training.lr_scheduler, optimizer=optimizer)

        # Create the Trainer instance
        callbacks = instantiate(cfg.training.callbacks)
        callbacks = [cb for name, cb in callbacks.items()]
        additional_tracker_config = OmegaConf.to_container(cfg, resolve=True)
        trainer = RoBaTTrainer(
            trainer_args=trainer_args,
            model=model,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            train_dataloader=train_dataloader,
            eval_dataloader=ds["validation"],
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            additional_tracker_config=additional_tracker_config,
        )

        # summarize the model
        logger.info(f"Model summary:")
        logger.info(str(trainer.summary()))

        # %%
        start_time = time.time()
        logger.info("Training started.")
        trainer.train()
        end_time = time.time()
        training_time = timedelta(seconds=end_time - start_time)
        logger.info(f"Training time: {training_time}")
        logger.info("Training completed")
        trainer.save_state(training_output_dir)
        logger.info(f"Training state saved to {training_output_dir}")

# %%
if __name__ == "__main__":
    # Run the main function
    main()