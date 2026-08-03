# %%
from collections import defaultdict
from typing import Literal, Optional, List, Dict
from logging import getLogger

import numpy
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

from datasets import (
    DatasetDict,
    Dataset,
    load_dataset,
    Features,
    Sequence,
    Value,
    Array2D
)

RENAME_COLUMN_DICT = {
    "cell_id": "cell_id",
    "cycle_idx": "cycle_idx",
    "time": "time",
    "voltage_per_time": "voltage_per_time",
    "current_per_time": "current_per_time",
    "mask": "mask",
    "first_discharge_capacity": "first_discharge_capacity",
    "state_of_health_per_cycle": "state_of_health",
    "label_discharge_capacity_per_cycle": "label_discharge_capacity",
    "label_state_of_health_per_cycle": "label_state_of_health",
}

# %%
def connect_discrete_time(
        batch: Dict[str, List],
        time_threshold: float = 1, # units: minutes
    ):
    """
    Connect the discrete time data into a single time series.
    """
    batch_time = batch["time"] # (cell_idx, cycle_len, time_len)

    ret = defaultdict(list)
    for cell_time in batch_time:
        ret_cell_time = []
        for time in cell_time:
            time = numpy.array(time, dtype=numpy.float32) # (time_len, )
            time_diff = numpy.diff(time)
            large_time_diff_indices = numpy.where(
                numpy.abs(time_diff) > time_threshold
            )[0]
            if len(large_time_diff_indices) == 0:
                ret_cell_time.append(time)
                continue
            time_to_be_added = numpy.zeros_like(time, dtype=numpy.float32)
            for i in large_time_diff_indices:
                time_to_be_added[i+1:] += -time_diff[i] + numpy.median(time_diff)
            ret_cell_time.append(time + time_to_be_added)
        ret["time"].append(ret_cell_time)
    return ret

# %%
def interpolate_discharge_capacity_per_cycle(
        batch: Dict[str, List],
        interpolate_soh_threshold: float = 0.005,
    ) -> Dict[str, List]:
    batch_cycle_idx = batch["cycle_idx"] # (cell_idx, cycle_len)
    batch_discharge_capacity_per_cycle = batch["discharge_capacity_per_cycle"] # (cell_idx, cycle_len)
    batch_time = batch["time"] # (cell_idx, cycle_len, time_len)
    batch_voltage_per_time = batch["voltage_per_time"] # (cell_idx, cycle_len, time_len)
    batch_current_per_time = batch["current_per_time"] # (cell_idx, cycle_len, time_len)

    ret: Dict[str, List] = defaultdict(list)
    cell_iterator = zip(
        batch_cycle_idx,
        batch_discharge_capacity_per_cycle,
        batch_time,
        batch_voltage_per_time,
        batch_current_per_time,
    )
    for cell_iter in cell_iterator:
        (
            cell_cycle_idx,
            cell_dq,
            cell_time, # (cycle_len, time_len)
            cell_voltage, # (cycle_len, time_len)
            cell_current, # (cycle_len, time_len)
        ) = cell_iter
        cell_cycle_idx = numpy.array(cell_cycle_idx, dtype=numpy.float32) # (cycle_len, )
        cell_dq = numpy.array(cell_dq, dtype=numpy.float32) # (cycle_len, )
        cycle_soh = cell_dq / cell_dq[0]  # (cycle_len, )
        interped_mask = numpy.zeros_like(cell_dq, dtype=bool)
        last_contiguous_mask = numpy.zeros_like(cell_dq, dtype=bool)
        while True:
            masked_pos = numpy.where(
                numpy.abs(numpy.diff(cycle_soh[~last_contiguous_mask])) >= interpolate_soh_threshold
            )[0] + 1 # change next position when difference is larger than threshold
            if len(masked_pos) == 0:
                break
            interped_mask[masked_pos] = True
            last_contiguous_mask = (
                (interped_mask[::-1].cumprod() == True) # reverse cumulative product to find last contiguous block
                [::-1]  # reverse back to original order
            )
            mask = interped_mask & (~last_contiguous_mask)  # only interpolate inner values
            cycle_soh[mask] = interp1d(
                cell_cycle_idx[~interped_mask],
                cycle_soh[~interped_mask],
            )(cell_cycle_idx[mask])
        cell_cycle_idx = cell_cycle_idx[~last_contiguous_mask]
        cell_dq = cell_dq[~last_contiguous_mask]
        if last_contiguous_mask.sum() > 0:
            cell_time = cell_time[:-last_contiguous_mask.sum()]
            cell_voltage = cell_voltage[:-last_contiguous_mask.sum()]
            cell_current = cell_current[:-last_contiguous_mask.sum()]
            interped_mask = interped_mask[:-last_contiguous_mask.sum()]

        # interpolate the columns
        cell_dq[interped_mask] = interp1d(
            cell_cycle_idx[~interped_mask],
            cell_dq[~interped_mask],
        )(cell_cycle_idx[interped_mask])

        # store the results
        ret["cycle_idx"].append(cell_cycle_idx)
        ret["discharge_capacity_per_cycle"].append(cell_dq)
        ret["time"].append(cell_time)
        ret["voltage_per_time"].append(cell_voltage)
        ret["current_per_time"].append(cell_current)
        assert len(cell_dq) == len(cell_time) == len(cell_voltage) == len(cell_current), \
            f"len(cell_dq) {len(cell_dq)} != len(cell_time) {len(cell_time)} != len(cell_voltage) {len(cell_voltage)} != len(cell_current) {len(cell_current)}"
    assert len(ret["discharge_capacity_per_cycle"]) == len(batch_cycle_idx), f"len(ret['discharge_capacity_per_cycle']) {len(ret['discharge_capacity_per_cycle'])} != len(batch_cycle_idx) {len(batch_cycle_idx)}"
    return ret

# %%
def _bacon_watts(
        n: numpy.ndarray,
        q1: float,
        k1: float,
        k2: float,
        n1: float,
        gamma: float,
    ) -> numpy.ndarray:
    """
    Bacon-Watts bilinear model: two linear segments joined smoothly at
    the breakpoint `n1` (the knee cycle). `gamma` controls how sharp the
    transition is; smaller gamma approximates a hard breakpoint.
    """
    return q1 + k1 * (n - n1) + k2 * (n - n1) * numpy.tanh((n - n1) / gamma)

def fit_knee_point(
        cell_cycle_idx: numpy.ndarray,
        cell_dq: numpy.ndarray,
        min_margin_fraction: float = 0.05,
        r2_improvement_threshold: float = 0.02,
    ) -> Dict[str, float]:
    """
    Fit the Bacon-Watts bilinear model to a single cell's raw (variable-length)
    discharge_capacity-vs-cycle curve to estimate the knee cycle (onset of
    accelerated fade). A cell is considered `knee_confirmed=False` (censored)
    when the fit fails to converge, the estimated knee falls at/near the
    boundary of the observed cycle range (i.e. not actually observed), or the
    bilinear fit isn't meaningfully better than a single straight line.
    """
    n_min, n_max = cell_cycle_idx.min(), cell_cycle_idx.max()
    gamma = max((n_max - n_min) * 0.01, 1.0)
    n1_init = (n_min + n_max) / 2
    p0 = [cell_dq[0], 0.0, 0.0, n1_init]
    try:
        popt, _ = curve_fit(
            lambda n, q1, k1, k2, n1: _bacon_watts(n, q1, k1, k2, n1, gamma=gamma),
            cell_cycle_idx, cell_dq, p0=p0, maxfev=10000,
        )
    except RuntimeError:
        return {"knee_cycle": float("nan"), "knee_confirmed": False}
    q1, k1, k2, n1 = popt

    margin = (n_max - n_min) * min_margin_fraction
    if not (n_min + margin <= n1 <= n_max - margin):
        # estimated knee sits at/beyond the observed range -> not actually observed
        return {"knee_cycle": float("nan"), "knee_confirmed": False}

    linear_fit = numpy.polyfit(cell_cycle_idx, cell_dq, deg=1)
    linear_pred = numpy.polyval(linear_fit, cell_cycle_idx)
    bilinear_pred = _bacon_watts(cell_cycle_idx, q1, k1, k2, n1, gamma=gamma)

    ss_tot = numpy.sum((cell_dq - cell_dq.mean()) ** 2)
    r2_linear = 1 - numpy.sum((cell_dq - linear_pred) ** 2) / ss_tot
    r2_bilinear = 1 - numpy.sum((cell_dq - bilinear_pred) ** 2) / ss_tot

    if (r2_bilinear - r2_linear) < r2_improvement_threshold:
        # no meaningful two-phase pattern observed yet
        return {"knee_cycle": float("nan"), "knee_confirmed": False}

    return {"knee_cycle": float(n1), "knee_confirmed": True}

def fit_knee_point_batch(
        batch: Dict[str, List],
        min_margin_fraction: float = 0.05,
        r2_improvement_threshold: float = 0.02,
    ) -> Dict[str, List]:
    """
    Batched wrapper around `fit_knee_point`, run once per cell on the raw
    (pre-chunking) discharge_capacity-vs-cycle curve.
    """
    batch_cycle_idx = batch["cycle_idx"] # (cell_idx, cycle_len)
    batch_discharge_capacity_per_cycle = batch["discharge_capacity_per_cycle"] # (cell_idx, cycle_len)

    ret: Dict[str, List] = defaultdict(list)
    for cell_cycle_idx, cell_dq in zip(batch_cycle_idx, batch_discharge_capacity_per_cycle):
        cell_cycle_idx = numpy.array(cell_cycle_idx, dtype=numpy.float32)
        cell_dq = numpy.array(cell_dq, dtype=numpy.float32)
        knee = fit_knee_point(
            cell_cycle_idx, cell_dq,
            min_margin_fraction=min_margin_fraction,
            r2_improvement_threshold=r2_improvement_threshold,
        )
        ret["knee_cycle"].append(knee["knee_cycle"])
        ret["knee_confirmed"].append(knee["knee_confirmed"])
    return dict(ret)

# %%
def fit_critical_event(
        cell_cycle_idx: numpy.ndarray,
        cell_dq: numpy.ndarray,
        eol_threshold: float = 0.8,
        min_deviation: float = 0.01,
        confident_deviation: float = 0.03,
        margin_fraction: float = 0.05,
        min_observed_cycles: int = 20,
    ) -> Dict[str, float]:
    """
    Classify a cell's raw (pre-chunking) discharge_capacity-vs-cycle curve
    into one of three "critical event" states, and locate the event cycle
    when possible. This is a separate, independent labeling path from
    fit_knee_point/fit_knee_point_batch above (Bacon-Watts, left untouched) --
    it uses the Improved Kneedle (IK) method (Zhu et al. 2025) instead, which
    has no nonlinear optimizer step and is far more robust to sharp,
    near-discontinuous drops (empirically: 31% detection rate via Bacon-Watts
    vs 100% via IK on the RWTH cells, which fail to converge specifically on
    their steepest drops).

    event_type:
      - "KNEE": a P2 (accelerating knee) is confidently detected via IK --
        event_cycle = P2 cycle. Checked first, since it is the earlier and
        more informative of the two events when it exists.
      - "NO_KNEE_EOL": no confident knee, but the cell's SOH crosses
        eol_threshold somewhere in the observed data -- event_cycle = that
        observed crossing cycle. EOL is an objective, directly-observed
        quantity whenever it appears in the data, so unlike an earlier
        version of this function this does *not* additionally require the
        curve to be "confidently linear" (R^2-gated) -- the knee check above
        already gates out cells with a real, confidently-detected knee, so
        this branch only fires when IK did not find one.
      - "INVALID_OR_UNCERTAIN": neither of the above could be established
        with confidence -- too few observed cycles, a knee-like deviation
        too weak/borderline to trust, a knee detected right at the edge of
        the observed range (not reliably "observed"), or no knee found *and*
        the observed data never reaches eol_threshold either. Callers must
        exclude this bucket from the event-distance loss -- do NOT invent a
        fallback event cycle here, since "detector couldn't confirm" is not
        the same claim as "genuinely no knee exists" (e.g. RWTH's most
        dramatic drops were exactly this kind of false negative under the
        older Bacon-Watts fit).
    """
    n = len(cell_cycle_idx)
    default = dict(event_type="INVALID_OR_UNCERTAIN", event_cycle=float("nan"), p2_deviation=float("nan"))
    if n < min_observed_cycles:
        return default

    x, y = cell_cycle_idx, cell_dq
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    if x_max <= x_min or y_max <= y_min:
        return default

    # Try KNEE (P2) first via IK: normalize to [0,1]^2, take the signed
    # distance from the diagonal reference path (0,1)-(1,0); the point of
    # max positive distance is P2.
    x_N = (x - x_min) / (x_max - x_min)
    y_N = (y - y_min) / (y_max - y_min)
    window = min(n - (1 - n % 2), 21)
    y_N_s = savgol_filter(y_N, window_length=window, polyorder=2) if window >= 5 else y_N
    yd_plus = y_N_s - (1 - x_N)
    idx = int(numpy.argmax(yd_plus))
    deviation = float(yd_plus[idx])

    if deviation > min_deviation:
        p2_cycle = float(x[idx])
        margin = (x_max - x_min) * margin_fraction
        near_edge = not (x_min + margin <= p2_cycle <= x_max - margin)
        if deviation >= confident_deviation and not near_edge:
            return dict(event_type="KNEE", event_cycle=p2_cycle, p2_deviation=deviation)

    # No confident knee -> fall back to EOL, but only if it's directly
    # observed in the data (never extrapolated beyond what we actually saw).
    soh = y / y[0]
    below_eol = numpy.where(soh <= eol_threshold)[0]
    if len(below_eol) > 0:
        return dict(event_type="NO_KNEE_EOL", event_cycle=float(x[below_eol[0]]), p2_deviation=deviation)

    return dict(event_type="INVALID_OR_UNCERTAIN", event_cycle=float("nan"), p2_deviation=deviation)

def fit_critical_event_batch(
        batch: Dict[str, List],
        eol_threshold: float = 0.8,
        min_deviation: float = 0.01,
        confident_deviation: float = 0.03,
        margin_fraction: float = 0.05,
        min_observed_cycles: int = 20,
    ) -> Dict[str, List]:
    """
    Batched wrapper around fit_critical_event, run once per cell on the raw
    (pre-chunking) discharge_capacity-vs-cycle curve -- mirrors
    fit_knee_point_batch's calling convention above.
    """
    batch_cycle_idx = batch["cycle_idx"] # (cell_idx, cycle_len)
    batch_discharge_capacity_per_cycle = batch["discharge_capacity_per_cycle"] # (cell_idx, cycle_len)

    ret: Dict[str, List] = defaultdict(list)
    for cell_cycle_idx, cell_dq in zip(batch_cycle_idx, batch_discharge_capacity_per_cycle):
        cell_cycle_idx = numpy.array(cell_cycle_idx, dtype=numpy.float32)
        cell_dq = numpy.array(cell_dq, dtype=numpy.float32)
        event = fit_critical_event(
            cell_cycle_idx, cell_dq,
            eol_threshold=eol_threshold,
            min_deviation=min_deviation,
            confident_deviation=confident_deviation,
            margin_fraction=margin_fraction,
            min_observed_cycles=min_observed_cycles,
        )
        ret["event_type"].append(event["event_type"])
        ret["event_cycle"].append(event["event_cycle"])
    return dict(ret)

# %%
def random_time_sampling(
        batch: Dict[str, List],
        random_time_len: int=128,
        sampling_count: int=64,
    ):
    """
    Randomly sample time data from the batch.
    """
    logger = getLogger(__name__ + ".random_time_sampling")
    batch_ref = batch["ref"] # (cell_idx, )
    batch_cell_id = batch["cell_id"] # (cell_idx, )
    batch_cycle_idx = batch["cycle_idx"] # (cell_idx, cycle_len)
    batch_discharge_capacity_per_cycle = batch["discharge_capacity_per_cycle"] # (cell_idx, cycle_len)
    batch_time = batch["time"] # (cell_idx, cycle_len, time_len)
    batch_voltage_per_time = batch["voltage_per_time"] # (cell_idx, cycle_len, time_len)
    batch_current_per_time = batch["current_per_time"] # (cell_idx, cycle_len, time_len)
    # knee_cycle/knee_confirmed only exist when fit_knee_point_batch has run upstream
    # (ds_preprocess_for_train's trajectory_prediction path); pass them through
    # unchanged when present, and leave the output untouched when absent (e.g.
    # ds_preprocess_for_eval, which doesn't fit knee points).
    has_knee_fields = "knee_cycle" in batch
    batch_knee_cycle = batch.get("knee_cycle", [float("nan")] * len(batch_ref)) # (cell_idx, )
    batch_knee_confirmed = batch.get("knee_confirmed", [False] * len(batch_ref)) # (cell_idx, )
    # event_type/event_cycle only exist when fit_critical_event_batch has run
    # upstream; same pass-through convention as the knee fields above.
    has_event_fields = "event_type" in batch
    batch_event_type = batch.get("event_type", ["INVALID_OR_UNCERTAIN"] * len(batch_ref)) # (cell_idx, )
    batch_event_cycle = batch.get("event_cycle", [float("nan")] * len(batch_ref)) # (cell_idx, )

    ret = defaultdict(list)
    for _ in range(sampling_count):
        cell_iterator = zip(
            batch_ref,
            batch_cell_id,
            batch_cycle_idx,
            batch_discharge_capacity_per_cycle,
            batch_time,
            batch_voltage_per_time,
            batch_current_per_time,
            batch_knee_cycle,
            batch_knee_confirmed,
            batch_event_type,
            batch_event_cycle,
        )
        for cell_iter in cell_iterator:
            (
                cell_ref,
                cell_id,
                cell_cycle_idx,
                cell_dq,
                cell_time,
                cell_voltage,
                cell_current,
                cell_knee_cycle,
                cell_knee_confirmed,
                cell_event_type,
                cell_event_cycle,
            ) = cell_iter

            time_len_per_cycle = numpy.array([
                len(time_t) for time_t in cell_time
            ])
            cell_should_skip = (
                (time_len_per_cycle < 2 * random_time_len).sum()
                > time_len_per_cycle.shape[0] * 0.01
            )  # if more than 1% of cycles have too short time length
            if cell_should_skip:
                logger.warning(
                    f"Cell {cell_id} has too short time length time_len_per_cycle.mean() {time_len_per_cycle.mean()} < 2 * random_time_len {2 * random_time_len}. "
                    "skipping this cell."
                )
            cycle_iterator = zip(
                cell_time,
                cell_voltage,
                cell_current,
            )
            cycle_len = len(cell_cycle_idx)
            time = numpy.zeros((cycle_len, random_time_len), dtype=numpy.float32)
            voltage_per_time = numpy.zeros((cycle_len, random_time_len), dtype=numpy.float32)
            current_per_time = numpy.zeros((cycle_len, random_time_len), dtype=numpy.float32)
            cell_cycle_idx = numpy.array(cell_cycle_idx, dtype=numpy.float32)
            cell_dq = numpy.array(cell_dq, dtype=numpy.float32)

            for cycle_iter_idx, cycle_iter in enumerate(cycle_iterator):
                time_t, time_v, time_i = cycle_iter
                # time_t: (time_len, ), time_v: (time_len, ), time_i: (time_len, )
                if len(time_t) < 2 * random_time_len:
                    time_t = cell_time[cycle_iter_idx - 1]  # use previous cycle data
                    time_v = cell_voltage[cycle_iter_idx - 1]
                    time_i = cell_current[cycle_iter_idx - 1]
                    logger.info(
                        f"Cell {cell_id} cycle idx {cycle_iter_idx} has too short time length"
                        f" Changed to previous cycle data."
                    )
                random_idx = numpy.random.choice(
                    len(time_t),
                    size=random_time_len,
                    replace=False,
                )
                random_idx.sort()

                time[cycle_iter_idx] = numpy.array([time_t[i] for i in random_idx], dtype=numpy.float32)
                voltage_per_time[cycle_iter_idx] = numpy.array([time_v[i] for i in random_idx], dtype=numpy.float32)
                current_per_time[cycle_iter_idx] = numpy.array([time_i[i] for i in random_idx], dtype=numpy.float32)

            ret["ref"].append(cell_ref)
            ret["cell_id"].append(cell_id)
            ret["cycle_idx"].append(cell_cycle_idx)
            ret["discharge_capacity_per_cycle"].append(cell_dq)
            ret["time"].append(time)
            ret["voltage_per_time"].append(voltage_per_time)
            ret["current_per_time"].append(current_per_time)
            if has_knee_fields:
                ret["knee_cycle"].append(cell_knee_cycle)
                ret["knee_confirmed"].append(cell_knee_confirmed)
            if has_event_fields:
                ret["event_type"].append(cell_event_type)
                ret["event_cycle"].append(cell_event_cycle)

    assert len(ret["cycle_idx"]) == sampling_count * len(batch_cycle_idx), f"len(ret['cycle_idx']) {len(ret['cycle_idx'])} != sampling_count {sampling_count} * cell_len {len(batch_cycle_idx)}"

    return dict(ret)

# %%
def split_cycle(
        batch,
        split_cycle_len: int=256,
        padding_value: float=-100.0,
        padding_side: Literal["left", "right"]="left",
        for_trajectory_pred: Optional[bool]=False,
        trajectory_pred_len: int=128,
        knee_window_alpha: float=0.15,
    ):
    """
    Split the cycle data into chunks of length `split_cycle_len`.

    When `for_trajectory_pred` is True, each chunk also gets a per-future-cycle
    binary "knee within window" label (`knee_label`) and a mask (`knee_mask`,
    True == exclude from the knee loss) derived from the cell's Bacon-Watts
    `knee_cycle`/`knee_confirmed` fields. The window size is
    `knee_window_alpha * (that cell's total observed cycle life)`, so it scales
    with each cell's own lifespan instead of a fixed cycle count.

    Separately (and independently of the above), each chunk also gets a
    scalar `event_distance` (cycles remaining from this chunk's last input
    cycle to the cell's IK-based critical event -- P2 if event_type=="KNEE",
    EOL if event_type=="NO_KNEE_EOL", clamped at 0) and `event_mask` (True ==
    exclude, for event_type=="INVALID_OR_UNCERTAIN" cells), derived from the
    cell's `event_type`/`event_cycle` fields (see fit_critical_event). This
    feeds the h_last-scalar event-distance head on RoBaTForTrajectoryPrediction.
    """
    batch_ref = batch["ref"] # (cell_idx, )
    batch_cell_id = batch["cell_id"] # (cell_idx)
    batch_cycle_idx = batch["cycle_idx"] # (cell_idx, cycle_len)
    batch_discharge_capacity_per_cycle = batch["discharge_capacity_per_cycle"] # (cell_idx, cycle_len)
    batch_time = batch["time"] # (cell_idx, cycle_len, time_len)
    batch_voltage_per_time = batch["voltage_per_time"] # (cell_idx, cycle_len, time_len)
    batch_current_per_time = batch["current_per_time"] # (cell_idx, cycle_len, time_len)
    # see random_time_sampling for why these default to "unconfirmed" placeholders;
    # has_knee_fields also gates whether knee_label/knee_mask are emitted below, so
    # callers that never fit knee points (e.g. ds_preprocess_for_eval) are unaffected.
    has_knee_fields = "knee_cycle" in batch
    batch_knee_cycle = batch.get("knee_cycle", [float("nan")] * len(batch_ref)) # (cell_idx, )
    batch_knee_confirmed = batch.get("knee_confirmed", [False] * len(batch_ref)) # (cell_idx, )
    # event_type/event_cycle only exist when fit_critical_event_batch has run
    # upstream; has_event_fields gates whether event_distance/event_mask are
    # emitted below, same convention as has_knee_fields above.
    has_event_fields = "event_type" in batch
    batch_event_type = batch.get("event_type", ["INVALID_OR_UNCERTAIN"] * len(batch_ref)) # (cell_idx, )
    batch_event_cycle = batch.get("event_cycle", [float("nan")] * len(batch_ref)) # (cell_idx, )

    ret = defaultdict(list)
    cell_iterator = zip(
        batch_ref,
        batch_cell_id,
        batch_cycle_idx,
        batch_discharge_capacity_per_cycle,
        batch_time,
        batch_voltage_per_time,
        batch_current_per_time,
        batch_knee_cycle,
        batch_knee_confirmed,
        batch_event_type,
        batch_event_cycle,
    )
    for cell_iter in cell_iterator:
        (
            cell_ref,
            cell_id,
            cell_cycle_idx,
            cell_dq,
            cell_time,
            cell_voltage,
            cell_current,
            cell_knee_cycle,
            cell_knee_confirmed,
            cell_event_type,
            cell_event_cycle,
        ) = cell_iter

        cell_cycle_idx = numpy.array(cell_cycle_idx, dtype=numpy.float32) # (cycle_len, )
        cell_dq = numpy.array(cell_dq, dtype=numpy.float32) # (cycle_len, )
        cell_time = numpy.array(cell_time, dtype=numpy.float32) # (cycle_len, time_len)
        cell_voltage = numpy.array(cell_voltage, dtype=numpy.float32) # (cycle_len, time_len)
        cell_current = numpy.array(cell_current, dtype=numpy.float32) # (cycle_len, time_len)
        cell_total_cycle_life = cell_cycle_idx[-1]

        time_len = cell_time.shape[1]
        last_chunk_pos = (
            len(cell_cycle_idx) - 1
            if not for_trajectory_pred # next cycle from previous cycles
            else len(cell_cycle_idx) - trajectory_pred_len
        )
        if last_chunk_pos <= 0:
            continue
        # if 1,000 cycle and SOH prediction, 999(1,000-1) is the last input cycle
        # if 1,000 cycle and trajectory prediction with 100 cycle,
        # 900(1,000-100) is the last input cycle
        chunks_idx = numpy.array_split(
            range(last_chunk_pos),
            numpy.arange(split_cycle_len, last_chunk_pos, split_cycle_len),
        )
        for chunk_idx in chunks_idx:
            if len(chunk_idx) == 0:
                continue
            chunk_mask = numpy.zeros(
                (split_cycle_len, ),
                dtype=numpy.bool
            )
            chunk_cycle_idx = numpy.full(
                (split_cycle_len, ),
                fill_value=padding_value,
                dtype=numpy.float32,
            )
            chunk_label_dq = numpy.full(
                (split_cycle_len, ),
                fill_value=padding_value,
                dtype=numpy.float32,
            )
            chunk_cycle_soh = numpy.full(
                (split_cycle_len, ),
                fill_value=padding_value,
                dtype=numpy.float32,
            )
            chunk_label_soh = numpy.full(
                (split_cycle_len, ),
                fill_value=padding_value,
                dtype=numpy.float32,
            )
            chunk_time = numpy.full(
                (split_cycle_len, time_len),
                fill_value=padding_value,
                dtype=numpy.float32,
            )
            chunk_voltage = numpy.full(
                (split_cycle_len, time_len),
                fill_value=padding_value,
                dtype=numpy.float32,
            )
            chunk_current = numpy.full(
                (split_cycle_len, time_len),
                fill_value=padding_value,
                dtype=numpy.float32,
            )

            if padding_side == "left":
                padding_len = split_cycle_len - len(chunk_idx)
                chunk_mask[:padding_len] = True
                chunk_cycle_idx[padding_len:] = cell_cycle_idx[chunk_idx]
                chunk_label_dq[padding_len:] = cell_dq[chunk_idx + 1] # next cycle from previous cycles
                chunk_cycle_soh[padding_len:] = cell_dq[chunk_idx] / cell_dq[chunk_idx[0]]
                chunk_label_soh[padding_len:] = cell_dq[chunk_idx + 1] / cell_dq[chunk_idx[0]] # next cycle from previous cycles
                chunk_time[padding_len:] = cell_time[chunk_idx]
                chunk_voltage[padding_len:] = cell_voltage[chunk_idx]
                chunk_current[padding_len:] = cell_current[chunk_idx]
            elif padding_side == "right":
                raise ValueError("right padding is not supported")
            else:
                raise ValueError(f"Invalid padding_side: {padding_side}")

            if for_trajectory_pred:
                trajectory_prediction_idx = (
                    numpy.arange(trajectory_pred_len)
                    + chunk_idx[-1] + 1
                )
                chunk_label_dq = cell_dq[
                    trajectory_prediction_idx
                ]
                chunk_label_soh = cell_dq[
                    trajectory_prediction_idx
                ] / cell_dq[chunk_idx[0]]
                # actual absolute cycle number for each predicted/label position,
                # needed for post-hoc EOL crossing detection (see evaluate.py)
                chunk_label_cycle_idx = cell_cycle_idx[trajectory_prediction_idx]

                if has_knee_fields and cell_knee_confirmed:
                    knee_window = knee_window_alpha * cell_total_cycle_life
                    future_cycle_idx = chunk_label_cycle_idx
                    time_to_knee = cell_knee_cycle - future_cycle_idx
                    chunk_knee_label = (
                        (time_to_knee >= 0) & (time_to_knee <= knee_window)
                    ).astype(numpy.float32)
                    chunk_knee_mask = numpy.zeros((trajectory_pred_len, ), dtype=numpy.bool_)
                else:
                    # knee not confirmed for this cell (censored), or knee fitting
                    # wasn't run upstream at all -> exclude from knee loss entirely
                    chunk_knee_label = numpy.zeros((trajectory_pred_len, ), dtype=numpy.float32)
                    chunk_knee_mask = numpy.ones((trajectory_pred_len, ), dtype=numpy.bool_)

                if has_event_fields and cell_event_type in ("KNEE", "NO_KNEE_EOL"):
                    # scalar target for the h_last-scalar event head (variant A):
                    # cycles remaining from c0 (this chunk's last input cycle) to
                    # the cell's critical event (P2 if KNEE, EOL if NO_KNEE_EOL),
                    # clamped at 0 once the event has already passed. Cells whose
                    # detector couldn't confidently resolve KNEE vs NO_KNEE_EOL
                    # (event_type == INVALID_OR_UNCERTAIN) are excluded entirely --
                    # see fit_critical_event's docstring for why this must not
                    # silently fall back to EOL.
                    c0 = cell_cycle_idx[chunk_idx[-1]]
                    chunk_event_distance = numpy.float32(max(cell_event_cycle - c0, 0.0))
                    chunk_event_mask = numpy.bool_(False)
                else:
                    chunk_event_distance = numpy.float32(0.0)
                    chunk_event_mask = numpy.bool_(True)

            ret["ref"].append(cell_ref)
            ret["cell_id"].append(cell_id)
            ret["mask"].append(chunk_mask)
            ret["cycle_idx"].append(chunk_cycle_idx)
            ret["first_discharge_capacity"].append(cell_dq[chunk_idx[0]])
            ret["state_of_health_per_cycle"].append(chunk_cycle_soh)
            ret["label_discharge_capacity_per_cycle"].append(chunk_label_dq)
            ret["label_state_of_health_per_cycle"].append(chunk_label_soh)
            ret["time"].append(chunk_time)
            ret["voltage_per_time"].append(chunk_voltage)
            ret["current_per_time"].append(chunk_current)
            if for_trajectory_pred:
                ret["label_cycle_idx"].append(chunk_label_cycle_idx)
            if for_trajectory_pred and has_knee_fields:
                ret["knee_label"].append(chunk_knee_label)
                ret["knee_mask"].append(chunk_knee_mask)
            if for_trajectory_pred and has_event_fields:
                ret["event_distance"].append(chunk_event_distance)
                ret["event_mask"].append(chunk_event_mask)
    if len(ret) == 0:
        empty_ret = {
            "ref": [],
            "cell_id": [],
            "mask": [],
            "cycle_idx": [],
            "first_discharge_capacity": [],
            "state_of_health_per_cycle": [],
            "label_discharge_capacity_per_cycle": [],
            "label_state_of_health_per_cycle": [],
            "time": [],
            "voltage_per_time": [],
            "current_per_time": []
        }
        if for_trajectory_pred:
            empty_ret.update({"label_cycle_idx": []})
        if for_trajectory_pred and has_knee_fields:
            empty_ret.update({"knee_label": [], "knee_mask": []})
        if for_trajectory_pred and has_event_fields:
            empty_ret.update({"event_distance": [], "event_mask": []})
        return empty_ret
    else:
        return dict(ret)

# %%
def ds_preprocess_for_train(
        ds_name: str,
        model_purpose: Literal["next_cycle_prediction", "trajectory_prediction"],
        random_time_len: int,
        sampling_count: int,
        split_cycle_len: int,
        connect_time_threshold: Optional[float] = 1.0,
        interpolate_soh_threshold: Optional[float] = 0.005, # None means no interpolation
        padding_value: float = -100.0,
        padding_side: Literal["left", "right"] = "left",
        trajectory_pred_len: Optional[int] = None,
        refs_to_remove: Optional[List[str]] = None,
        knee_window_alpha: float = 0.15,
        use_knee_classifier: bool = False,
        use_event_head: bool = False,
    ) -> DatasetDict:
    logger = getLogger(__name__ + ".ds_preprocess_for_train")
    ds = load_dataset(ds_name)
    # connect discrete time
    if connect_time_threshold is not None:
        ds = ds.map(
            connect_discrete_time,
            batched=True,
            batch_size=8,
            fn_kwargs={
                "time_threshold": connect_time_threshold,
            },
            desc="Connect discrete time",
        )
        logger.info(f"Connected discrete time with threshold {connect_time_threshold} minutes")
    # interpolate discharge capacity per cycle
    if interpolate_soh_threshold is not None:
        # interpolate cycle
        ds = ds.map(
            interpolate_discharge_capacity_per_cycle,
            batched=True,
            batch_size=8,
            fn_kwargs={
                "interpolate_soh_threshold": interpolate_soh_threshold,
            },
            desc="Interpolate cycle",
        )
        logger.info(f"Interpolated discharge capacity per cycle with threshold {interpolate_soh_threshold}")

    # fit knee point (Bacon-Watts) per cell, on the raw (un-chunked) capacity curve
    # (only when actually needed -- this is a relatively expensive per-cell
    # curve_fit call, and inserting it mid-pipeline invalidates the datasets
    # cache for every step downstream of it)
    if model_purpose == "trajectory_prediction" and use_knee_classifier:
        ds = ds.map(
            fit_knee_point_batch,
            batched=True,
            batch_size=8,
            desc="Fit knee point (Bacon-Watts)",
        )
        logger.info("Fit knee point (Bacon-Watts) per cell")

    # fit critical event (IK-based P2, or EOL when confidently linear) per
    # cell, independently of the Bacon-Watts knee fit above -- see
    # fit_critical_event's docstring for why this is a separate labeling path.
    if model_purpose == "trajectory_prediction" and use_event_head:
        ds = ds.map(
            fit_critical_event_batch,
            batched=True,
            batch_size=8,
            desc="Fit critical event (IK P2 / EOL)",
        )
        logger.info("Fit critical event per cell (KNEE / NO_KNEE_EOL / INVALID_OR_UNCERTAIN)")

    # random time sampling
    for key in ds.keys():
        if key == "train":
            random_time_sampling_kwargs = {
                "random_time_len": random_time_len,
                "sampling_count": sampling_count,
            }
        else:
            # for eval, we sample only once
            random_time_sampling_kwargs = {
                "random_time_len": random_time_len,
                "sampling_count": 1,
            }
        ds[key] = ds[key].map(
            random_time_sampling,
            batched=True,
            batch_size=8,
            remove_columns=ds[key].column_names,
            fn_kwargs=random_time_sampling_kwargs,
            desc="Random time sampling",
        )
        random_time_sampling_kwargs_str = "\n".join(
            f"{key}={value}" for key, value in random_time_sampling_kwargs.items()
        )
        logger.info(
            f"Random time sampling for {key} dataset with\n{random_time_sampling_kwargs_str}."
        )
    features = Features({
        "ref": Value(dtype="string"),
        "cell_id": Value(dtype="string"),
        "cycle_idx": Sequence(Value(dtype="float32")),
        "discharge_capacity_per_cycle": Sequence(Value(dtype="float32")),
        "time": Array2D(shape=(None, random_time_len), dtype="float32"),
        "voltage_per_time": Array2D(shape=(None, random_time_len), dtype="float32"),
        "current_per_time": Array2D(shape=(None, random_time_len), dtype="float32"),
    })
    if model_purpose == "trajectory_prediction" and use_knee_classifier:
        features.update({
            "knee_cycle": Value(dtype="float32"),
            "knee_confirmed": Value(dtype="bool"),
        })
    if model_purpose == "trajectory_prediction" and use_event_head:
        features.update({
            "event_type": Value(dtype="string"),
            "event_cycle": Value(dtype="float32"),
        })
    ds = ds.cast(features)

    # split cycle
    split_cycle_kwargs = {
        "split_cycle_len": split_cycle_len,
        "padding_value": padding_value,
        "padding_side": padding_side,
        "for_trajectory_pred": False
    }
    if model_purpose == "trajectory_prediction":
        split_cycle_kwargs.update({
            "for_trajectory_pred": True,
            "trajectory_pred_len": trajectory_pred_len,
        })
    if model_purpose == "trajectory_prediction" and use_knee_classifier:
        split_cycle_kwargs.update({
            "knee_window_alpha": knee_window_alpha,
        })
    ds = ds.map(
        split_cycle,
        batched=True,
        batch_size=8,
        remove_columns=ds["train"].column_names,
        fn_kwargs=split_cycle_kwargs,
        desc="Split cycle",
    )
    split_cycle_kwargs_str = "\n".join(
        f"{key}={value}" for key, value in split_cycle_kwargs.items()
    )
    logger.info(
        f"Split cycle with\n{split_cycle_kwargs_str}."
    )
    features = Features({
        "ref": Value(dtype="string"),
        "cell_id": Value(dtype="string"),
        "cycle_idx": Sequence(Value(dtype="float32")),
        "time": Array2D(shape=(split_cycle_len, random_time_len), dtype="float32"),
        "voltage_per_time": Array2D(shape=(split_cycle_len, random_time_len), dtype="float32"),
        "current_per_time": Array2D(shape=(split_cycle_len, random_time_len), dtype="float32"),
        "mask": Sequence(Value(dtype="bool")),
        "first_discharge_capacity": Value(dtype="float32"),
        "state_of_health_per_cycle": Sequence(Value(dtype="float32")),
        "label_discharge_capacity_per_cycle": Sequence(Value(dtype="float32")),
        "label_state_of_health_per_cycle": Sequence(Value(dtype="float32")),
    })
    if model_purpose == "trajectory_prediction":
        features.update({
            "label_cycle_idx": Sequence(Value(dtype="float32")),
        })
    if model_purpose == "trajectory_prediction" and use_knee_classifier:
        features.update({
            "knee_label": Sequence(Value(dtype="float32")),
            "knee_mask": Sequence(Value(dtype="bool")),
        })
    if model_purpose == "trajectory_prediction" and use_event_head:
        features.update({
            "event_distance": Value(dtype="float32"),
            "event_mask": Value(dtype="bool"),
        })
    ds = ds.cast(features)
    ds = ds.rename_columns(RENAME_COLUMN_DICT)
    ds.set_format("torch")

    # remove ref
    if refs_to_remove is not None:
        # filter by ref
        train_ds = ds.pop("train")
        train_ds = train_ds.filter(
            lambda x: x["ref"] not in refs_to_remove,
            desc="Filter by ref",
        )
        train_references = set(list(train_ds["ref"]))
        logger.info(f"Train dataset references: {', '.join(train_references)}")
        ds = DatasetDict({
            "train": train_ds,
            "validation": ds.pop("validation"),
            "test": ds.pop("test"),
        })

    # set format
    return ds

# %%
def ds_preprocess_for_eval(
        ds_name: str,
        model_purpose: Literal["next_cycle_prediction", "trajectory_prediction"],
        random_time_len: int,
        split_cycle_len: int,
        connect_time_threshold: Optional[float] = 1.0,
        interpolate_soh_threshold: Optional[float] = 0.005, # None means no interpolation
        eval_ds_column: Literal["validation", "test"]="test",
        padding_value: float = -100.0,
        padding_side: Literal["left", "right"] = "left",
        trajectory_pred_len: Optional[int] = None,
        knee_window_alpha: float = 0.15,
        use_knee_classifier: bool = False,
        use_event_head: bool = False,
    ) -> DatasetDict:
    if model_purpose == "trajectory_prediction" and trajectory_pred_len is None:
        raise ValueError("trajectory_pred_len must be specified for trajectory prediction model purpose")
    logger = getLogger(__name__ + ".ds_preprocess_for_eval")
    ds = load_dataset(ds_name)
    ds.pop("train") # remove train dataset
    # connect discrete time
    if connect_time_threshold is not None:
        ds = ds.map(
            connect_discrete_time,
            batched=True,
            batch_size=8,
            fn_kwargs={
                "time_threshold": connect_time_threshold,
            },
            desc="Connect discrete time",
        )
        logger.info(f"Connected discrete time with threshold {connect_time_threshold} minutes")
    # interpolate discharge capacity per cycle
    if interpolate_soh_threshold is not None:
        # interpolate cycle
        ds = ds.map(
            interpolate_discharge_capacity_per_cycle,
            batched=True,
            batch_size=8,
            fn_kwargs={
                "interpolate_soh_threshold": interpolate_soh_threshold,
            },
            desc="Interpolate cycle",
        )
        logger.info(f"Interpolated discharge capacity per cycle with threshold {interpolate_soh_threshold}")

    # fit knee point (Bacon-Watts) per cell, on the raw (un-chunked) capacity curve
    if model_purpose == "trajectory_prediction" and use_knee_classifier:
        ds = ds.map(
            fit_knee_point_batch,
            batched=True,
            batch_size=8,
            desc="Fit knee point (Bacon-Watts)",
        )
        logger.info("Fit knee point (Bacon-Watts) per cell")

    # fit critical event (IK-based P2, or EOL when confidently linear) per
    # cell, independently of the Bacon-Watts knee fit above.
    if model_purpose == "trajectory_prediction" and use_event_head:
        ds = ds.map(
            fit_critical_event_batch,
            batched=True,
            batch_size=8,
            desc="Fit critical event (IK P2 / EOL)",
        )
        logger.info("Fit critical event per cell (KNEE / NO_KNEE_EOL / INVALID_OR_UNCERTAIN)")

    # random time sampling
    random_time_sampling_kwargs = {
        "random_time_len": random_time_len,
        "sampling_count": 1,  # for eval, we sample only once
    }
    ds = ds.map(
        random_time_sampling,
        batched=True,
        batch_size=8,
        remove_columns=ds[eval_ds_column].column_names,
        fn_kwargs=random_time_sampling_kwargs,
        desc="Random time sampling",
    )
    random_time_sampling_kwargs_str = "\n".join(
        f"{key}={value}" for key, value in random_time_sampling_kwargs.items()
    )
    logger.info(
        f"Random time sampling for {eval_ds_column} dataset with\n{random_time_sampling_kwargs_str}."
    )
    features = Features({
        "ref": Value(dtype="string"),
        "cell_id": Value(dtype="string"),
        "cycle_idx": Sequence(Value(dtype="int32")),
        "discharge_capacity_per_cycle": Sequence(Value(dtype="float32")),
        "time": Array2D(shape=(None, random_time_len), dtype="float32"),
        "voltage_per_time": Array2D(shape=(None, random_time_len), dtype="float32"),
        "current_per_time": Array2D(shape=(None, random_time_len), dtype="float32"),
    })
    if model_purpose == "trajectory_prediction" and use_knee_classifier:
        features.update({
            "knee_cycle": Value(dtype="float32"),
            "knee_confirmed": Value(dtype="bool"),
        })
    if model_purpose == "trajectory_prediction" and use_event_head:
        features.update({
            "event_type": Value(dtype="string"),
            "event_cycle": Value(dtype="float32"),
        })
    ds = ds.cast(features)

    # split cycle
    split_cycle_kwargs = {
        "split_cycle_len": split_cycle_len,
        "padding_value": padding_value,
        "padding_side": padding_side,
        "for_trajectory_pred": False
    }
    if model_purpose == "trajectory_prediction":
        split_cycle_kwargs.update({
            "for_trajectory_pred": True,
            "trajectory_pred_len": trajectory_pred_len,
        })
    if model_purpose == "trajectory_prediction" and use_knee_classifier:
        split_cycle_kwargs.update({
            "knee_window_alpha": knee_window_alpha,
        })
    ds = ds.map(
        split_cycle,
        batched=True,
        batch_size=8,
        remove_columns=ds[eval_ds_column].column_names,
        fn_kwargs=split_cycle_kwargs,
        desc="Split cycle",
    )
    split_cycle_kwargs_str = "\n".join(
        f"{key}={value}" for key, value in split_cycle_kwargs.items()
    )
    logger.info(
        f"Split cycle with\n{split_cycle_kwargs_str}."
    )
    features = Features({
        "ref": Value(dtype="string"),
        "cell_id": Value(dtype="string"),
        "cycle_idx": Sequence(Value(dtype="float32")),
        "time": Array2D(shape=(split_cycle_len, random_time_len), dtype="float32"),
        "voltage_per_time": Array2D(shape=(split_cycle_len, random_time_len), dtype="float32"),
        "current_per_time": Array2D(shape=(split_cycle_len, random_time_len), dtype="float32"),
        "mask": Sequence(Value(dtype="bool")),
        "first_discharge_capacity": Value(dtype="float32"),
        "state_of_health_per_cycle": Sequence(Value(dtype="float32")),
        "label_discharge_capacity_per_cycle": Sequence(Value(dtype="float32")),
        "label_state_of_health_per_cycle": Sequence(Value(dtype="float32")),
    })
    if model_purpose == "trajectory_prediction":
        features.update({
            "label_cycle_idx": Sequence(Value(dtype="float32")),
        })
    if model_purpose == "trajectory_prediction" and use_knee_classifier:
        features.update({
            "knee_label": Sequence(Value(dtype="float32")),
            "knee_mask": Sequence(Value(dtype="bool")),
        })
    if model_purpose == "trajectory_prediction" and use_event_head:
        features.update({
            "event_distance": Value(dtype="float32"),
            "event_mask": Value(dtype="bool"),
        })
    ds = ds.cast(features)
    ds = ds.rename_columns(RENAME_COLUMN_DICT)

    # create eval dataset
    eval_ds = defaultdict(lambda : defaultdict(list))
    for i, eval_d in enumerate(ds[eval_ds_column]):
        eval_key = f"{eval_d['ref']}/{eval_d['cell_id']}"
        eval_ds[eval_key] = {key: eval_ds[eval_key][key] + [value] for key, value in eval_d.items()}
    eval_ds = {key: Dataset.from_dict(value) for key, value in eval_ds.items()}
    eval_ds = DatasetDict(eval_ds)

    # set format
    eval_ds.set_format("torch")
    return eval_ds

# %%