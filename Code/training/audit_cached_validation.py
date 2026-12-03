"""Re-score saved VALIDATION predictions only; no images, model loading or training.

The prediction file must include id/knee in original validation order. Survival
columns must be in that same order. Outputs are written once to a new JSON file.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from survival_metrics import evaluate_survival, fit_validation_calibrator, apply_hazard_scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--survival', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    train = pd.read_csv(root/'splits_patch1_clean/train.csv')
    val = pd.read_csv(root/'splits_patch1_clean/val.csv')
    pred = pd.read_csv(args.predictions)
    if len(pred) != len(val):
        raise ValueError('Expected the entire unchanged validation cohort')
    for column in ['id', 'knee', 'event_indicator', 'time_to_event_m']:
        if not np.array_equal(pred[column].to_numpy(), val[column].to_numpy()):
            raise ValueError(f'Validation alignment failed: {column}')
    if set(train.id) & set(pred.id):
        raise ValueError('Training and validation participants overlap')
    surv = pd.read_csv(args.survival, index_col=0)
    surv.index = surv.index.astype(float)
    inputs = (train.time_to_event_m, train.event_indicator,
              val.time_to_event_m, val.event_indicator, pred.log_risk)
    metrics = evaluate_survival(*inputs, surv)
    calibration = fit_validation_calibrator(*inputs, surv)
    calibrated = evaluate_survival(*inputs, apply_hazard_scale(surv, calibration['gamma']))
    payload = {'uncalibrated': metrics, 'calibration': calibration,
               'apparent_validation_calibrated': calibrated,
               'note': 'Calibration fitted and assessed on the same validation data; apparent IBS is optimistic, not independent evidence.'}
    with open(args.output, 'x') as stream:
        json.dump(payload, stream, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
