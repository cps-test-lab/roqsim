# SPDX-License-Identifier: Apache-2.0
"""Whether rebuilt frames are drawn on the device the run drew on (roqsim.rebuild.gl_comparison)."""

from __future__ import annotations

from roqsim.rebuild import gl_comparison

CPU = {"backend": "egl", "device": "llvmpipe (LLVM 20.1.2, 256 bits)", "software": True}
GPU = {"backend": "egl", "device": "NVIDIA RTX A2000 12GB/PCIe/SSE2", "software": False}


def test_the_same_device_is_the_runs():
    assert gl_comparison([CPU], [CPU])["same_device"] is True


def test_another_device_is_not():
    assert gl_comparison([CPU], [GPU])["same_device"] is False
    assert gl_comparison([CPU], [CPU, GPU])["same_device"] is False


def test_it_cannot_be_told_where_a_side_says_nothing():
    # A recording from before the record, a run that drew nothing, a rebuild that drew nothing.
    assert gl_comparison(None, [CPU])["same_device"] is None
    assert gl_comparison([], [CPU])["same_device"] is None
    assert gl_comparison([CPU], [])["same_device"] is None


def test_an_unread_device_is_not_a_match():
    # Two contexts whose device string could not be read are not known to be one device.
    unread = {"backend": "egl", "device": "", "software": None}
    assert gl_comparison([unread], [unread])["same_device"] is None
    assert gl_comparison([CPU, unread], [CPU])["same_device"] is None


def test_both_sides_are_handed_on():
    assert gl_comparison([CPU], [GPU]) == {"run": [CPU], "rebuild": [GPU], "same_device": False}
