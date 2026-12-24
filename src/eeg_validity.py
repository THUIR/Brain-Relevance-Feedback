"""Shared missing-EEG policy. A numeric score of zero is valid.
The prrvious version uses data sampled from the positive or negative distribution when the required data is missing, this version fixed it."""
import numpy as np


def has_eeg(eeg):
    values = eeg.get('fs') if isinstance(eeg, dict) else eeg
    return values is not None and np.size(values) > 0


def scored_feedback(docs, interactions, scores, *, use_land):
    """Keep scored feedback in order, without promoting viewed docs to future docs."""
    kept = {}
    ids = set()
    for key, events in interactions.items():
        valid = []
        for event in events:
            if event['motion'] == 'land' and not use_land:
                # UDR uses the click, not the landing EEG, after a scored snippet.
                if valid:
                    valid.append(event)
                break
            if scores.get(str(event['idx'])) is not None:
                valid.append(event)
        if valid:
            kept[key] = valid
            ids.add(valid[0]['d'])
    return [doc for doc in docs if doc in ids], kept
