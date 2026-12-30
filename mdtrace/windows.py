"""Complete Welch windows for density and velocity spectra."""

import numpy as np


class WindowPlan:
    def __init__(self, params, frames):
        length = getattr(params, "spectrum_segment", None)
        if length is None:
            length = frames // params.num_blocks
            hop = length
            count = params.num_blocks
        else:
            hop = getattr(params, "spectrum_hop", None)
            if hop is None:
                hop = length // 2
            if not 1 <= hop <= length:
                raise ValueError("require 1 <= spectrum_hop <= spectrum_segment")
            count = 1 + (frames - length) // hop
        if not 2 <= length <= frames:
            raise ValueError("each spectrum segment needs at least two saved frames and must fit the trajectory")
        self.length = length
        self.hop = hop
        self.count = count
        self.used = length + (count - 1) * hop
        self.dt = params.time_step * params.output_data_stride / 1000.0
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("saved frame interval must be finite and positive")
        self.starts = range(0, self.used - length + 1, hop)
        self.window = getattr(params, "spectrum_window", "boxcar")
        if self.window == "hann":
            # Periodic Hann taper for an FFT of exactly 'length' samples.
            self.taper = np.hanning(length + 1)[:-1]
        elif self.window == "boxcar":
            self.taper = np.ones(length)
        else:
            raise ValueError("spectrum_window must be hann or boxcar")
        self.power = np.dot(self.taper, self.taper)
        self.df = 1.0 / (length * self.dt)

    def check_times(self, times):
        if (len(times) != self.used or not np.isfinite(times).all()
                or not np.allclose(np.diff(times), self.dt, rtol=1e-5, atol=1e-8)):
            raise ValueError("trajectory times must agree with time_step * output_data_stride")
