"""Frame timing for golden-angle radial DCE binned into frames of `spf` consecutive spokes.

Convention used everywhere in this study: time 0 = first spoke of the dynamic segment, and a frame's
time stamp is the CENTRE of its acquisition window. Using the frame start instead shifts every curve by
half a frame (2.1 s at 8 spokes) and biases onset times and fitted kinetic parameters.
"""
import numpy as np


def frame_edges(n_frames, spf, spoke_time):
    """(start, end) of every frame in seconds, shape (n_frames, 2)."""
    d = spf * spoke_time
    start = np.arange(n_frames) * d
    return np.stack([start, start + d], axis=1)


def frame_centers(n_frames, spf, spoke_time):
    e = frame_edges(n_frames, spf, spoke_time)
    return e.mean(axis=1)


def n_frames(n_spokes, spf):
    """Frames made from the spokes; leftover spokes (< spf) are dropped, as in demo_dce_recon."""
    return n_spokes // spf


def spoke_time_from_header(tr_s, partitions):
    """Stack-of-stars: one spoke angle is repeated for every acquired partition, so
    time per spoke = TR x partitions. [VERIFY] against the scan duration in the h5 header."""
    return tr_s * partitions
