"""Reference transformations for 1-kHz Dataset 2 recordings.

The distributed Dataset 2 MAT files already contain 256-Hz trial arrays.
Do not apply make_trials to those arrays. No device or robot API is needed.
"""
import numpy as np
from scipy import signal

CHANNELS = ["O1", "O2", "Pz", "PO3", "PO4", "Oz", "PO8", "PO7", "POz"]


def make_trials(raw, starts):
    """Convert an MNE Raw object to 4-s trials given aligned 1-kHz sample offsets.

    starts contains integer offsets from the start of the file, in block/trial
    order, after aligning the stimulus and recording clocks. Input is in volts.
    Output is [trial, electrode, 1024] in microvolts, prior to the offline bandpass.
    """
    if raw.info["sfreq"] != 1000:
        raise ValueError("Expected 1000 Hz")
    raw = raw.copy().load_data()
    raw.filter(l_freq=0.5, h_freq=None, method="fir", fir_design="firwin", verbose=False)
    raw.filter(l_freq=None, h_freq=100., method="fir", fir_design="firwin", verbose=False)
    raw.notch_filter(freqs=50., method="fir", fir_design="firwin", verbose=False)
    out = []
    for start in starts:
        if int(start) != start or start < 0 or start+4000 > raw.n_times:
            raise ValueError("Invalid event offset")
        samples = raw.get_data(picks=CHANNELS, start=int(start), stop=int(start)+4000)
        out.append(signal.resample(samples*1.e6, 1024, axis=-1))
    return np.asarray(out, dtype=np.float32)


def process_buffer(eeg):
    """Transform a complete [9, 1000] online buffer in model electrode order."""
    x = np.asarray(eeg)
    if x.shape != (9, 1000) or not np.isfinite(x).all():
        raise ValueError("Expected a finite 1-s buffer of 9 electrodes at 1 kHz")
    b, a = signal.iirnotch(50./500., Q=30.)
    x = signal.filtfilt(b, a, x, axis=-1)
    b, a = signal.butter(4, [5./500., 80./500.], btype="bandpass")
    x = signal.filtfilt(b, a, x, axis=-1)
    x = signal.resample(x, 256, axis=-1)
    x -= x.mean(axis=-1, keepdims=True)
    return (x/(x.std(axis=-1, keepdims=True)+1.e-6)).astype(np.float32)
