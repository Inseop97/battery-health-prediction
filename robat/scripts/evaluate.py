# %%
import os
import re
import json
import logging
import logging.config
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from tqdm.autonotebook import tqdm
from typing import (
    Literal,
    List,
    Dict,
    Optional,
    get_args,
)

import numpy
import pandas

from scipy.stats import gaussian_kde

import matplotlib
matplotlib.use("Agg")  # Use a non-interactive backend for matplotlib to accelerate the script

from matplotlib import pyplot

# %%
def get_eval_ds_kwargs(
        hydra_config: Dict,
        model_config: Dict,
        ds_name: str="Inseop97/battery-health-prediction",
        eval_ds_column: str="test",
        split_cycle_len: int=256,
    ) -> Dict[str, str]:
    architecture = model_config["architectures"][0]
    training_config = hydra_config["training"]
    if architecture == "RoBaTForNextCyclePrediction":
        model_purpose = "next_cycle_prediction"
    elif architecture == "RoBaTForTrajectoryPrediction":
        model_purpose = "trajectory_prediction"
    else:
        raise ValueError(f"Unsupported model architecture: {architecture}")
    return {
        "ds_name": ds_name,
        "model_purpose": model_purpose,
        "random_time_len": model_config["random_time_len"],
        "split_cycle_len": split_cycle_len,
        "connect_time_threshold": training_config["ds"]["connect_time_threshold"],
        "interpolate_soh_threshold": training_config["ds"]["interpolate_soh_threshold"],
        "eval_ds_column": eval_ds_column,
        "padding_value": model_config["padding_value"],
        "padding_side": model_config["padding_side"],
        "trajectory_pred_len": model_config["ode_prediction_len"],
        "use_knee_classifier": model_config.get("use_knee_classifier", False),
        "knee_window_alpha": training_config["ds"].get("knee_window_alpha", 0.15),
        "use_event_head": model_config.get("use_event_head", False),
    }

# %%
def find_eol_crossing_cycle(
        cycle_idx: numpy.ndarray,
        pred_soh: numpy.ndarray,
        eol_threshold: float = 0.8,
    ) -> Optional[float]:
    """
    Post-hoc EOL detection for a trajectory_prediction model: no training or
    learned parameters are needed here, since EOL is defined as the point
    where SOH crosses `eol_threshold` (default 80% capacity retention) --
    thresholding the model's own already-forecasted SOH trajectory is enough.

    Args:
        cycle_idx: absolute cycle number for each predicted point, shape (n, )
        pred_soh: model-predicted SOH for each of those cycles, shape (n, )
        eol_threshold: SOH level that defines EOL (default 0.8 == 80% fade)

    Returns:
        The first cycle at which the forecast crosses at/below
        `eol_threshold`, or None if the forecast never crosses it.
    """
    order = numpy.argsort(cycle_idx)
    cycle_idx, pred_soh = cycle_idx[order], pred_soh[order]
    below_threshold = numpy.where(pred_soh <= eol_threshold)[0]
    if len(below_threshold) == 0:
        return None
    return float(cycle_idx[below_threshold[0]])

# %%
def compute_event_early_warning_metrics(
        event_pred: numpy.ndarray,
        event_distance: numpy.ndarray,
        thresholds_cycles: List[int] = [10, 30, 50],
    ) -> Dict[str, float]:
    """
    Reframes the event-distance regression as a binary "is the critical event
    imminent (within K cycles)?" alert, evaluated at several K thresholds.
    This is derived post-hoc from the same scalar the regression head already
    outputs (no separate classification head): alert = event_pred <= K vs.
    ground truth = event_distance <= K. Meant to isolate the head's near-term
    early-warning behavior from its (much less reliable) far-horizon distance
    estimate.
    """
    from sklearn.metrics import precision_score, recall_score, f1_score

    metrics = {}
    for k in thresholds_cycles:
        true_alert = event_distance <= k
        pred_alert = event_pred <= k
        metrics[f"event early-warning precision (<= {k} cycles)"] = precision_score(
            true_alert, pred_alert, zero_division=0
        )
        metrics[f"event early-warning recall (<= {k} cycles)"] = recall_score(
            true_alert, pred_alert, zero_division=0
        )
        metrics[f"event early-warning F1 (<= {k} cycles)"] = f1_score(
            true_alert, pred_alert, zero_division=0
        )
    return metrics

# %%
def evaluate(
        eval_root_dir: Path,
        ds_name: str="Inseop97/battery-health-prediction",
        split_cycle_len: int=256,
        save_eval_df: bool=True,
        log_level: str="INFO",
        log_filename: str=None,
        eval_ds_column: Literal["validation", "test"]="test",
        cpu_only: bool=False,
    ) -> pandas.DataFrame:

    # the below imports are imported later to accelerate the script loading time
    import torch

    from accelerate import Accelerator

    from sklearn.metrics import (
        root_mean_squared_error,
        mean_absolute_error,
        r2_score,
        precision_score,
        recall_score,
        f1_score,
        average_precision_score,
    )

    from datasets import DatasetDict
    from omegaconf import OmegaConf
    from safetensors.torch import load_file

    from robat import models
    from robat.models import RoBaTConfig
    from robat.logger import generate_logging_config
    from robat.datasets.ds_preprocess import ds_preprocess_for_eval
    from robat.training.trainer_base import SaveTopModelCallback

    for logger_name in ["robat", "transformers", "accelerate"]:
        logging_config = generate_logging_config(
            logger_name=logger_name,
            level="INFO",
            file_name=log_filename,
            using_file_handler=True if not log_filename is None else False,
            using_stream_handler=True,
        )
        logging.config.dictConfig(logging_config)

    logger = logging.getLogger("robat")

    every_saved_models: Dict[Path, Path] = {}
    for root, _, files in os.walk(eval_root_dir):
        root = Path(root)
        if re.search(r"repeat=(\d+)", str(root.name)) is None:
            continue
        if any(p.startswith("_") for p in root.parts):
            continue  # skip hidden directories
        if not "trainer_state.json" in files:
            continue # skip directories if training is not terminated
        every_saved_models[root] = SaveTopModelCallback.get_model_ckpt(root)
    if not every_saved_models:
        raise ValueError(f"No saved models found in {eval_root_dir}")
    logger.info(f"Found {len(every_saved_models)} saved models in {eval_root_dir}")

    every_saved_models = dict(sorted(every_saved_models.items()))

    every_eval_ds: Dict[str, DatasetDict] = {} # pre-load datasets to avoid reloading
    for model_dir, model_ckpt in every_saved_models.items():
        ds_kwags = get_eval_ds_kwargs(
            hydra_config=OmegaConf.load(model_dir.parents[0] / "config.yaml"),
            model_config=json.load(open(model_ckpt / "config.json")),
            ds_name=ds_name,
            eval_ds_column=eval_ds_column,
            split_cycle_len=split_cycle_len,
        )
        eval_key = " ".join(f"{key}={value}" for key, value in ds_kwags.items())
        if eval_key in every_eval_ds:
            continue

        every_eval_ds[eval_key] = ds_preprocess_for_eval(**ds_kwags)
        logger.info(f"evalulation dataset prepared for {eval_key}")

    eval_df = defaultdict(list)
    accelerator = Accelerator(cpu=cpu_only)
    for model_dir, model_ckpt in every_saved_models.items():
        config = json.load(open(model_ckpt / "config.json"))
        hydra_config = OmegaConf.load(model_dir.parents[0] / "config.yaml")
        metric_filepath = model_dir / f"{eval_ds_column}_metrics.json"
        ds_kwargs = get_eval_ds_kwargs(
            hydra_config=hydra_config,
            model_config=config,
            ds_name=ds_name,
            eval_ds_column=eval_ds_column,
            split_cycle_len=split_cycle_len,
        )
        eval_key = " ".join(f"{key}={value}" for key, value in ds_kwargs.items())
        architecture = config.pop("architectures")[0]

        if os.path.exists(metric_filepath):
            metrics = json.load(open(metric_filepath))
            logger.info(f"Metrics: {metrics}")
            logger.info(f"Metrics already exist for {model_dir}, skipping evaluation.")
        else:
            ds = every_eval_ds[eval_key]
            model_class = getattr(models, architecture)
            model = model_class(RoBaTConfig(**config))
            state_dict = load_file(model_ckpt / "model.safetensors")
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            logger.info(f"Missing keys when loading pretrained weights: {missing}")
            logger.info(f"Unexpected keys when loading pretrained weights: {unexpected}")
            model = accelerator.prepare(model)
            model.eval()
            logger.info(f"Loaded model on CPU from {model_ckpt}")
            logger.info(f"Model config: {config}")

            logger.info(f"Evaluation is performed on {accelerator.device}")
            progress_bar = tqdm(total=len(ds), desc=f"Evaluating {model_dir}")
            overall_label_and_pred = defaultdict(lambda: defaultdict(list))
            for cell_id, data in ds.items():
                ref = cell_id.split("/")[0]
                progress_bar.set_postfix({"processing cell id": cell_id})
                inp = {
                    "first_discharge_capacity": data["first_discharge_capacity"][:],
                    "state_of_health": data["state_of_health"][:],
                    "time": data["time"][:],
                    "voltage_per_time": data["voltage_per_time"][:],
                    "current_per_time": data["current_per_time"][:],
                    "mask": data["mask"][:],
                    "label_discharge_capacity": data["label_discharge_capacity"][:],
                    "label_state_of_health": data["label_state_of_health"][:],
                }
                inp = {k: v.to(accelerator.device) for k, v in inp.items()}
                with torch.no_grad():
                    pred = model(**inp)
                mask = data["label_discharge_capacity"][:] == config["padding_value"]
                if hydra_config.model.model_purpose == "next_cycle_prediction":
                    pred_discharge_capacity = (
                        pred.discharge_capacity[:][~mask]
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    label_discharge_capacity = (
                        data["label_discharge_capacity"][:][~mask]
                        .detach()
                        .cpu()
                        .numpy()
                    )
                elif hydra_config.model.model_purpose == "trajectory_prediction":
                    pred_discharge_capacity = (
                        pred.discharge_capacity
                        .detach()
                        .cpu()
                        .numpy()
                    ).reshape(-1, )
                    label_discharge_capacity = (
                        data[:]["label_discharge_capacity"]
                        .detach()
                        .cpu()
                        .numpy()
                    ).reshape(-1, )
                pred_soh = pred_discharge_capacity / data["first_discharge_capacity"][0].item()
                label_soh = label_discharge_capacity / data["first_discharge_capacity"][0].item()
                overall_label_and_pred[ref]["cell_id"].append(cell_id)
                overall_label_and_pred[ref]["pred_discharge_capacity"].append(pred_discharge_capacity)
                overall_label_and_pred[ref]["label_discharge_capacity"].append(label_discharge_capacity)
                if hydra_config.model.model_purpose == "trajectory_prediction":
                    # post-hoc EOL detection: no training needed, just threshold
                    # the model's own already-forecasted SOH trajectory at 80%
                    label_cycle_idx = (
                        data[:]["label_cycle_idx"]
                        .detach()
                        .cpu()
                        .numpy()
                    ).reshape(-1, )
                    pred_eol_cycle = find_eol_crossing_cycle(
                        cycle_idx=label_cycle_idx,
                        pred_soh=pred_soh,
                    )
                    overall_label_and_pred[ref]["pred_eol_cycle"].append(pred_eol_cycle)
                    if config.get("use_knee_classifier", False) and pred.knee_logit is not None:
                        knee_prob = (
                            torch.sigmoid(pred.knee_logit)
                            .detach()
                            .cpu()
                            .numpy()
                        ).reshape(-1, )
                        knee_label = (
                            data[:]["knee_label"]
                            .detach()
                            .cpu()
                            .numpy()
                        ).reshape(-1, )
                        knee_mask = (
                            data[:]["knee_mask"]
                            .detach()
                            .cpu()
                            .numpy()
                        ).reshape(-1, )
                        knee_valid = ~knee_mask
                        overall_label_and_pred[ref]["knee_prob"].append(knee_prob[knee_valid])
                        overall_label_and_pred[ref]["knee_label"].append(knee_label[knee_valid])
                    if config.get("use_event_head", False) and pred.event_pred is not None:
                        # event_pred is one scalar per chunk (h_last-scalar variant A) --
                        # compare directly against the true cycles-to-event; since both
                        # are measured from the same anchor cycle c0, |pred - true| in
                        # cycles equals the error in the implied event cycle itself.
                        event_pred = (
                            pred.event_pred
                            .detach()
                            .cpu()
                            .numpy()
                        ).reshape(-1, )
                        event_distance = (
                            data[:]["event_distance"]
                            .detach()
                            .cpu()
                            .numpy()
                        ).reshape(-1, )
                        event_mask = (
                            data[:]["event_mask"]
                            .detach()
                            .cpu()
                            .numpy()
                        ).reshape(-1, )
                        event_valid = ~event_mask
                        overall_label_and_pred[ref]["event_pred"].append(event_pred[event_valid])
                        overall_label_and_pred[ref]["event_distance"].append(event_distance[event_valid])
                overall_label_and_pred[ref]["pred_state_of_health"].append(pred_soh)
                overall_label_and_pred[ref]["label_state_of_health"].append(label_soh)
                progress_bar.update(1)
            progress_bar.close()

            for ref, ref_label_and_pred in overall_label_and_pred.items():
                for key, value in ref_label_and_pred.items():
                    overall_label_and_pred[ref][key] = numpy.hstack(value)

            metrics: Dict[str, Dict[str, float]] = {}
            for ref, ref_label_and_pred in overall_label_and_pred.items():
                # Calculate metrics
                dq_rmse = root_mean_squared_error(
                    y_true=ref_label_and_pred["label_discharge_capacity"],
                    y_pred=ref_label_and_pred["pred_discharge_capacity"]
                )
                dq_mae = mean_absolute_error(
                    y_true=ref_label_and_pred["label_discharge_capacity"],
                    y_pred=ref_label_and_pred["pred_discharge_capacity"]
                )
                dq_r2 = r2_score(
                    y_true=ref_label_and_pred["label_discharge_capacity"],
                    y_pred=ref_label_and_pred["pred_discharge_capacity"]
                )
                metrics[ref] ={
                    "discharge_capacity RMSE (mAh)": dq_rmse * 1e3,
                    "discharge_capacity MAE (mAh)": dq_mae * 1e3,
                    "discharge_capacity R2 (%)": dq_r2 * 100,
                }
                soh_rmse = root_mean_squared_error(
                    y_true=ref_label_and_pred["label_state_of_health"],
                    y_pred=ref_label_and_pred["pred_state_of_health"]
                )
                soh_mae = mean_absolute_error(
                    y_true=ref_label_and_pred["label_state_of_health"],
                    y_pred=ref_label_and_pred["pred_state_of_health"]
                )
                soh_r2 = r2_score(
                    y_true=ref_label_and_pred["label_state_of_health"],
                    y_pred=ref_label_and_pred["pred_state_of_health"]
                )
                metrics[ref].update({
                    "state_of_health RMSE (%)": soh_rmse * 100,
                    "state_of_health MAE (%)": soh_mae * 100,
                    "state_of_health R2 (%)": soh_r2 * 100,
                })
                if "knee_prob" in ref_label_and_pred and len(ref_label_and_pred["knee_prob"]) > 0:
                    # some refs (e.g. cells with no Bacon-Watts-confirmed knee)
                    # can end up with zero valid cycles here, so skip those
                    # instead of handing sklearn an empty array
                    knee_prob = ref_label_and_pred["knee_prob"]
                    knee_label = ref_label_and_pred["knee_label"]
                    knee_pred_binary = (knee_prob >= 0.5).astype(int)
                    metrics[ref].update({
                        "knee precision": precision_score(knee_label, knee_pred_binary, zero_division=0),
                        "knee recall": recall_score(knee_label, knee_pred_binary, zero_division=0),
                        "knee F1": f1_score(knee_label, knee_pred_binary, zero_division=0),
                        "knee PR-AUC": average_precision_score(knee_label, knee_prob),
                    })
                if "event_pred" in ref_label_and_pred and len(ref_label_and_pred["event_pred"]) > 0:
                    event_pred = ref_label_and_pred["event_pred"]
                    event_distance = ref_label_and_pred["event_distance"]
                    event_abs_err = numpy.abs(event_pred - event_distance)
                    metrics[ref].update({
                        "event distance MAE (cycles)": mean_absolute_error(event_distance, event_pred),
                        "event distance RMSE (cycles)": root_mean_squared_error(event_distance, event_pred),
                        "event tolerance acc (+/-3 cycles)": float((event_abs_err <= 3).mean()),
                        "event tolerance acc (+/-5 cycles)": float((event_abs_err <= 5).mean()),
                        "event tolerance acc (+/-10 cycles)": float((event_abs_err <= 10).mean()),
                        "event valid samples": int(len(event_pred)),
                    })
                    metrics[ref].update(
                        compute_event_early_warning_metrics(event_pred, event_distance)
                    )
            overall_dq_rmse = root_mean_squared_error(
                y_true=numpy.hstack([v["label_discharge_capacity"] for v in overall_label_and_pred.values()]),
                y_pred=numpy.hstack([v["pred_discharge_capacity"] for v in overall_label_and_pred.values()])
            )
            overall_dq_mae = mean_absolute_error(
                y_true=numpy.hstack([v["label_discharge_capacity"] for v in overall_label_and_pred.values()]),
                y_pred=numpy.hstack([v["pred_discharge_capacity"] for v in overall_label_and_pred.values()])
            )
            overall_dq_r2 = r2_score(
                y_true=numpy.hstack([v["label_discharge_capacity"] for v in overall_label_and_pred.values()]),
                y_pred=numpy.hstack([v["pred_discharge_capacity"] for v in overall_label_and_pred.values()])
            )
            overall_soh_rmse = root_mean_squared_error(
                y_true=numpy.hstack([v["label_state_of_health"] for v in overall_label_and_pred.values()]),
                y_pred=numpy.hstack([v["pred_state_of_health"] for v in overall_label_and_pred.values()])
            )
            overall_soh_mae = mean_absolute_error(
                y_true=numpy.hstack([v["label_state_of_health"] for v in overall_label_and_pred.values()]),
                y_pred=numpy.hstack([v["pred_state_of_health"] for v in overall_label_and_pred.values()])
            )
            overall_soh_r2 = r2_score(
                y_true=numpy.hstack([v["label_state_of_health"] for v in overall_label_and_pred.values()]),
                y_pred=numpy.hstack([v["pred_state_of_health"] for v in overall_label_and_pred.values()])
            )
            metrics["overall"] = {
                "discharge_capacity RMSE (mAh)": overall_dq_rmse * 1e3,
                "discharge_capacity MAE (mAh)": overall_dq_mae * 1e3,
                "discharge_capacity R2 (%)": overall_dq_r2 * 100,
                "state_of_health RMSE (%)": overall_soh_rmse * 100,
                "state_of_health MAE (%)": overall_soh_mae * 100,
                "state_of_health R2 (%)": overall_soh_r2 * 100,
            }
            if all("knee_prob" in v for v in overall_label_and_pred.values()):
                overall_knee_prob = numpy.hstack([v["knee_prob"] for v in overall_label_and_pred.values()])
                overall_knee_label = numpy.hstack([v["knee_label"] for v in overall_label_and_pred.values()])
                if len(overall_knee_prob) > 0:
                    overall_knee_pred_binary = (overall_knee_prob >= 0.5).astype(int)
                    metrics["overall"].update({
                        "knee precision": precision_score(overall_knee_label, overall_knee_pred_binary, zero_division=0),
                        "knee recall": recall_score(overall_knee_label, overall_knee_pred_binary, zero_division=0),
                        "knee F1": f1_score(overall_knee_label, overall_knee_pred_binary, zero_division=0),
                        "knee PR-AUC": average_precision_score(overall_knee_label, overall_knee_prob),
                    })
            if all("event_pred" in v for v in overall_label_and_pred.values()):
                overall_event_pred = numpy.hstack([v["event_pred"] for v in overall_label_and_pred.values()])
                overall_event_distance = numpy.hstack([v["event_distance"] for v in overall_label_and_pred.values()])
                if len(overall_event_pred) > 0:
                    overall_event_abs_err = numpy.abs(overall_event_pred - overall_event_distance)
                    metrics["overall"].update({
                        "event distance MAE (cycles)": mean_absolute_error(overall_event_distance, overall_event_pred),
                        "event distance RMSE (cycles)": root_mean_squared_error(overall_event_distance, overall_event_pred),
                        "event tolerance acc (+/-3 cycles)": float((overall_event_abs_err <= 3).mean()),
                        "event tolerance acc (+/-5 cycles)": float((overall_event_abs_err <= 5).mean()),
                        "event tolerance acc (+/-10 cycles)": float((overall_event_abs_err <= 10).mean()),
                        "event valid samples": int(len(overall_event_pred)),
                    })
                    metrics["overall"].update(
                        compute_event_early_warning_metrics(overall_event_pred, overall_event_distance)
                    )

            with open(metric_filepath, "w") as f:
                json.dump(metrics, f, indent=4)
            logger.info(f"Metrics saved to {metric_filepath}")
            logger.info(
                f"Discharge Capacity RMSE: {overall_dq_rmse * 1e3} mAh, MAE: {overall_dq_mae * 1e3} mAh, R2: {overall_dq_r2 * 100} %"
            )
            logger.info(
                f"State of Health RMSE: {overall_soh_rmse * 100} %, MAE: {overall_soh_mae * 100} %, R2: {overall_soh_r2 * 100} %"
            )

        # Save evaluation dataframe
        eval_df["model_dir"].append(str(model_dir))
        for ref, ref_metrics in metrics.items():
            for key, value in ref_metrics.items():
                eval_df[f"{key}/{ref}"].append(value)
        for key, value in config.items():
            eval_df[key].append(value)

    eval_df = pandas.DataFrame(eval_df)
    if save_eval_df:
        eval_df.to_csv("evaluation_results.csv", index=False)
        logger.info(f"Evaluation results saved to evaluation_results.csv")
    logger.info("Evaluation completed")
    return eval_df


# %%
def main() -> None:
    parser = ArgumentParser(description="Evaluate saved models")
    parser.add_argument(
        "eval_root_dir",
        type=str,
        help="Root directory containing saved models for evaluation.",
    )
    parser.add_argument(
        "--ds_name",
        type=str,
        default="Inseop97/battery-health-prediction",
        help="Name of the dataset to use for evaluation. Default: Inseop97/battery-health-prediction",
    )
    parser.add_argument(
        "--eval_ds_column",
        type=str,
        default="test",
        help="Column of the dataset to use for evaluation. Default: test.",
    )
    parser.add_argument(
        "--split_cycle_len",
        type=int,
        default=256,
        help="Length of the cycle to split the dataset. Default: 256.",
    )
    parser.add_argument(
        "--no_save_eval_df",
        action="store_false",
        help="Disable to save the evaluation results as a DataFrame. Default: True.",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="info",
        choices=["debug", "info", "warning", "error", "critical"],
        help="Log level for the evaluation logs. Default: info.",
    )
    parser.add_argument(
        "--log_filename",
        type=str,
        default=None,
        help="Name of the log file to save the evaluation logs. Default: evaluate.log.",
    )
    parser.add_argument(
        "--cpu_only",
        action="store_true",
        help="Force evaluation on CPU instead of the auto-detected accelerator (e.g. to work around a broken MPS backend on Mac). Default: False.",
    )
    args = parser.parse_args()
    eval_root_dir = Path(args.eval_root_dir)
    ds_name = args.ds_name
    split_cycle_len = args.split_cycle_len
    save_eval_df = args.no_save_eval_df
    log_filename = args.log_filename

    if not eval_root_dir.is_dir():
        raise ValueError(f"Provided eval_root_dir {eval_root_dir} is not a directory.")
    if not eval_root_dir.exists():
        raise ValueError(f"Provided eval_root_dir {eval_root_dir} does not exist.")

    evaluate(
        eval_root_dir=eval_root_dir,
        ds_name=ds_name,
        eval_ds_column=args.eval_ds_column,
        split_cycle_len=split_cycle_len,
        save_eval_df=save_eval_df,
        log_level=args.log_level.upper(),
        log_filename=log_filename,
        cpu_only=args.cpu_only,
    )

if __name__ == "__main__":
    main()