"""D2 switch labels on hand-made trajectories. Values are binary-exact (multiples of 1/16) so
gaps equal to δ are exactly δ in float64."""

import numpy as np
import pytest

from read2iso.switches import (
    count_switches,
    min_pairwise_gap,
    precision_recall,
    replicate_average,
    sign_changes,
    switch_confusion,
    switch_labels,
    window_times,
)


def test_clean_k2_switch():
    pi = [[0.875, 0.125], [0.125, 0.875]]
    labels = switch_labels(pi, 0.5)
    assert labels.shape == (1, 2, 2)
    assert labels[0, 0, 1] and labels[0, 1, 0]
    assert not labels[0, 0, 0] and not labels[0, 1, 1]
    assert count_switches(pi, 0.5) == 1


def test_gap_exactly_delta_on_both_sides_is_a_switch():
    pi = [[0.75, 0.25], [0.25, 0.75]]  # gaps +0.5, −0.5
    assert count_switches(pi, 0.5) == 1
    assert count_switches(pi, np.nextafter(0.5, 1.0)) == 0


def test_gap_exactly_delta_on_one_side_only():
    pi = [[0.625, 0.375], [0.125, 0.875]]  # gaps +0.25, −0.75
    assert count_switches(pi, 0.25) == 1
    assert count_switches(pi, np.nextafter(0.25, 1.0)) == 0


def test_sign_change_with_one_side_below_delta_is_not_a_switch():
    pi = [[0.625, 0.375], [0.4375, 0.5625]]  # gaps +0.25, −0.125
    assert sign_changes(pi)[0, 0, 1]
    assert count_switches(pi, 0.25) == 0
    assert count_switches(pi, 0.125) == 1


def test_large_gaps_without_sign_change_are_not_switches():
    pi = [[0.875, 0.125], [0.625, 0.375], [0.9375, 0.0625]]
    assert not sign_changes(pi).any()
    assert count_switches(pi, 0.0625) == 0


def test_touching_zero_is_not_a_sign_change():
    pi = [[0.75, 0.25], [0.5, 0.5], [0.25, 0.75]]
    assert not sign_changes(pi).any()
    assert count_switches(pi, 0.125) == 0


def test_slow_crossing_through_a_near_tie_is_not_a_switch():
    """G15 dead zone: the crossing is spread over an interval where the gap is below δ."""
    pi = [[0.75, 0.25], [0.53125, 0.46875], [0.25, 0.75]]  # gaps 0.5, 0.0625, −0.5
    assert sign_changes(pi)[:, 0, 1].tolist() == [False, True]
    assert count_switches(pi, 0.125) == 0
    assert count_switches(pi, 0.0625) == 1


def test_k3_labels_each_pair_and_interval():
    pi = [
        [0.625, 0.25, 0.125],
        [0.125, 0.25, 0.625],  # 0↔1 and 0↔2 cross; 1↔2 cross
        [0.125, 0.5, 0.375],  # 1↔2 cross back with gap 0.125
    ]
    labels = switch_labels(pi, 0.125)
    assert np.array_equal(labels, labels.transpose(0, 2, 1))
    assert labels[0, 0, 1] and labels[0, 0, 2] and labels[0, 1, 2]
    assert not labels[1, 0, 1] and not labels[1, 0, 2]
    assert labels[1, 1, 2]
    assert count_switches(pi, 0.125) == 4
    assert count_switches(pi, 0.25) == 1  # only 0↔2 at interval 0 clears 0.25 on both sides
    assert switch_labels(pi, 0.25)[0, 0, 2]


def test_min_pairwise_gap():
    pi = [[0.625, 0.25, 0.125], [0.125, 0.5, 0.375], [0.5, 0.25, 0.25]]
    assert min_pairwise_gap(pi) == 0.0
    assert min_pairwise_gap(pi[:2]) == 0.125
    assert min_pairwise_gap([[0.75, 0.25]]) == 0.5


def test_single_time_has_no_intervals():
    assert switch_labels([[0.75, 0.25]], 0.1).shape == (0, 2, 2)
    assert count_switches([[0.75, 0.25]], 0.1) == 0


@pytest.mark.parametrize("delta", [0.0, -0.1, np.nan, np.inf])
def test_invalid_delta_is_rejected(delta):
    with pytest.raises(ValueError, match="delta"):
        switch_labels([[0.75, 0.25], [0.25, 0.75]], delta)


@pytest.mark.parametrize(
    "pi", [[[1.0], [1.0]], [0.5, 0.5], np.zeros((0, 2)), [[np.nan, 0.5], [0.5, 0.5]]]
)
def test_invalid_trajectory_is_rejected(pi):
    with pytest.raises(ValueError):
        min_pairwise_gap(pi)


# --- M5 switch screen metrics (task 16): replicate averaging, windows, confusion counts ---


def test_replicate_average_uses_only_samples_with_reads():
    pi = np.array([[0.75, 0.25], [0.25, 0.75], [np.nan, np.nan], [0.5, 0.5]])
    time_index = np.array([0, 0, 1, 1])
    has_reads = np.array([True, True, False, True])
    out = replicate_average(pi, time_index, has_reads, fallback=np.full((2, 2), 0.125))
    np.testing.assert_array_equal(out, [[0.5, 0.5], [0.5, 0.5]])


def test_replicate_average_falls_back_where_no_sample_has_reads():
    pi = np.array([[0.75, 0.25], [np.nan, np.nan], [np.nan, np.nan]])
    out = replicate_average(pi, np.array([0, 1, 1]), np.array([True, False, False]),
                            fallback=np.array([[0.5, 0.5], [0.875, 0.125]]))
    np.testing.assert_array_equal(out, [[0.75, 0.25], [0.875, 0.125]])


@pytest.mark.parametrize("time_index", [np.array([0, 2]), np.array([-1, 0]), np.array([0])])
def test_replicate_average_rejects_bad_time_index(time_index):
    with pytest.raises(ValueError):
        replicate_average(np.full((2, 2), 0.5), time_index, np.array([True, True]), np.full((2, 2), 0.5))


def test_replicate_average_rejects_a_non_finite_used_value():
    with pytest.raises(ValueError, match="non-finite"):
        replicate_average(np.array([[np.nan, 0.5]]), np.array([0]), np.array([True]), np.full((1, 2), 0.5))


def test_window_times_are_the_endpoints_of_labeled_intervals():
    labels = switch_labels([[0.875, 0.125], [0.875, 0.125], [0.125, 0.875], [0.125, 0.875]], 0.5)
    np.testing.assert_array_equal(window_times(labels), [False, True, True, False])


def test_window_times_empty_without_labels():
    labels = switch_labels([[0.875, 0.125], [0.75, 0.25], [0.875, 0.125]], 0.1)
    assert not window_times(labels).any()


def test_window_times_of_a_sign_change_below_delta():
    pi = [[0.5625, 0.4375], [0.4375, 0.5625]]  # gap 0.125 < δ = 0.25: no D2 switch, but a rank reversal
    assert not window_times(switch_labels(pi, 0.25)).any()
    np.testing.assert_array_equal(window_times(sign_changes(pi)), [True, True])


def test_confusion_of_truth_with_itself():
    true = switch_labels([[0.875, 0.0625, 0.0625], [0.0625, 0.875, 0.0625], [0.0625, 0.0625, 0.875]], 0.5)
    tp, fp, fn = switch_confusion(true, true)
    assert (tp, fp, fn) == (count_switches([[0.875, 0.0625, 0.0625], [0.0625, 0.875, 0.0625],
                                             [0.0625, 0.0625, 0.875]], 0.5), 0, 0)
    assert precision_recall(tp, fp, fn) == (1.0, 1.0)


def test_confusion_counts_each_unordered_pair_once():
    true = np.zeros((1, 2, 2), dtype=bool)
    true[0, 0, 1] = true[0, 1, 0] = True
    predicted = np.zeros_like(true)
    assert switch_confusion(predicted, true) == (0, 0, 1)
    assert switch_confusion(true, predicted) == (0, 1, 0)


def test_confusion_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        switch_confusion(np.zeros((1, 2, 2), dtype=bool), np.zeros((1, 3, 3), dtype=bool))


@pytest.mark.parametrize("counts, expected", [
    ((0, 0, 0), (None, None)),
    ((0, 0, 3), (None, 0.0)),
    ((0, 2, 0), (0.0, None)),
    ((2, 2, 0), (0.5, 1.0)),
])
def test_precision_recall_zero_denominator_is_none(counts, expected):
    assert precision_recall(*counts) == expected
