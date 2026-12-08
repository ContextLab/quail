import pytest
import numpy as np
from quail.egg import Egg

# Expected lag-CRP shared by the four tests below (Kahana lab tutorial
# example): 8 items presented, recalled in the order 8 7 1 2 3 5 6 4.
# For each transition, every position not yet recalled adds one to the
# denominator of its lag:
#   8->7  lag -1   not yet recalled 1-7     -> lags -7 -6 -5 -4 -3 -2 -1
#   7->1  lag -6   not yet recalled 1-6     -> lags -6 -5 -4 -3 -2 -1
#   1->2  lag +1   not yet recalled 2-6     -> lags +1 +2 +3 +4 +5
#   2->3  lag +1   not yet recalled 3 4 5 6 -> lags +1 +2 +3 +4
#   3->5  lag +2   not yet recalled 4 5 6   -> lags +1 +2 +3
#   5->6  lag +1   not yet recalled 4 6     -> lags -1 +1
#   6->4  lag -2   not yet recalled 4       -> lag  -2
# lag   numerator/denominator   value
#  -8          0/0              NaN   (never possible; was 0.0)
#  -7          0/1              0
#  -6          1/2              0.5
#  -5          0/2              0
#  -4          0/2              0
#  -3          0/2              0
#  -2          1/3              0.333333
#  -1          1/3              0.333333
#   0           -               NaN
#  +1          3/4              0.75
#  +2          1/3              0.333333
#  +3          0/3              0
#  +4          0/2              0
#  +5          0/1              0
#  +6          0/0              NaN   (never possible; was 0.0)
#  +7          0/0              NaN   (never possible; was 0.0)
#  +8          0/0              NaN   (never possible; was 0.0)

def test_lagcrp_exact():
    # example from kahana lab lag-crp tutorial
    presented=[[['1', '2', '3', '4', '5', '6', '7', '8']]]
    recalled=[[['8', '7', '1', '2', '3', '5', '6', '4']]]
    egg = Egg(pres=presented, rec=recalled)
    assert np.allclose(egg.analyze('lagcrp').data.values,np.array([[np.nan, 0.0, 0.5, 0.0, 0.0, 0.0, 0.333333, 0.333333, np.nan, 0.75, 0.333333, 0.0, 0.0, 0.0, np.nan, np.nan, np.nan]]), equal_nan=True)

def test_lagcrp_exact_3d():
    presented=[[[[10, 0, 0], [20, 0, 0], [30, 0, 0], [40, 0, 0], [50, 0, 0],
                 [60, 0, 0], [70, 0, 0], [80, 0, 0]]]]
    recalled=[[[[80, 0, 0], [70, 0, 0], [10, 0, 0], [20, 0, 0], [30, 0, 0],
                [50, 0, 0], [60, 0, 0], [40, 0, 0]]]]
    egg = Egg(pres=presented, rec=recalled)
    assert np.allclose(egg.analyze('lagcrp', match='best', features='item').data.values,np.array([[np.nan, 0.0, 0.5, 0.0, 0.0, 0.0, 0.333333, 0.333333, np.nan, 0.75, 0.333333, 0.0, 0.0, 0.0, np.nan, np.nan, np.nan]]), equal_nan=True)

def test_lagcrp_best_euclidean():
    presented=[[[10, 20, 30, 40, 50, 60, 70, 80]]]
    recalled=[[[81, 71, 11, 21, 31, 51, 61, 41]]]
    egg = Egg(pres=presented, rec=recalled)
    assert np.allclose(egg.analyze('lagcrp', match='best', distance='euclidean', features='item').data.values,np.array([[np.nan, 0.0, 0.5, 0.0, 0.0, 0.0, 0.333333, 0.333333, np.nan, 0.75, 0.333333, 0.0, 0.0, 0.0, np.nan, np.nan, np.nan]]), equal_nan=True)

def test_lagcrp_best_euclidean_3d():
    presented=[[[[10, 0, 0], [20, 0, 0], [30, 0, 0], [40, 0, 0], [50, 0, 0],
                 [60, 0, 0], [70, 0, 0], [80, 0, 0]]]]
    recalled=[[[[81, 0, 0], [71, 0, 0], [11, 0, 0], [21, 0, 0], [31, 0, 0],
                [51, 0, 0], [61, 0, 0], [41, 0, 0]]]]
    egg = Egg(pres=presented, rec=recalled)
    assert np.allclose(egg.analyze('lagcrp', match='best', distance='euclidean', features='item').data.values,np.array([[np.nan, 0.0, 0.5, 0.0, 0.0, 0.0, 0.333333, 0.333333, np.nan, 0.75, 0.333333, 0.0, 0.0, 0.0, np.nan, np.nan, np.nan]]), equal_nan=True)

# def test_lagcrp_smooth_euclidean_3d():
#     presented=[[[[10, 0, 0], [20, 0, 0], [30, 0, 0], [40, 0, 0], [50, 0, 0],
#                  [60, 0, 0], [70, 0, 0], [80, 0, 0]]]]
#     recalled=[[[[10, 0, 0], [20, 0, 0], [30, 0, 0], [40, 0, 0], [50, 0, 0],
#                 [60, 0, 0], [70, 0, 0], [80, 0, 0]]]]
#     egg = Egg(pres=presented, rec=recalled)
#     np.allclose(egg.analyze('lagcrp', match='smooth', distance='euclidean', features='item').data.values, np.array([[np.nan, 980.875, 639.625, 442.54166667, 364.625, 380.875, 466.29166667, 595.875, np.nan,
#     744.625, 660.875, 546.29166667, 425.875, 324.625, 267.54166667, 279.625, 385.875]]))

# def test_lagcrp_smooth_euclidean_3d_multisubject():
#     presented=[[[[10, 0, 0], [20, 0, 0], [30, 0, 0], [40, 0, 0], [50, 0, 0],
#                  [60, 0, 0], [70, 0, 0], [80, 0, 0]]],
#                [[[10, 0, 0], [20, 0, 0], [30, 0, 0], [40, 0, 0], [50, 0, 0],
#                             [60, 0, 0], [70, 0, 0], [80, 0, 0]]]]
#     recalled=[[[[10, 0, 0], [20, 0, 0], [30, 0, 0], [40, 0, 0], [50, 0, 0],
#                 [60, 0, 0], [70, 0, 0], [80, 0, 0]]],
#               [[[10, 0, 0], [20, 0, 0], [30, 0, 0], [40, 0, 0], [50, 0, 0],
#                           [60, 0, 0], [70, 0, 0], [80, 0, 0]]]]
#     egg = Egg(pres=presented, rec=recalled)
#     np.allclose(egg.analyze('lagcrp', match='smooth', distance='euclidean', features='item').data.values, np.array([[np.nan, 980.875, 639.625, 442.54166667, 364.625, 380.875, 466.29166667, 595.875, np.nan,
#     744.625, 660.875, 546.29166667, 425.875, 324.625, 267.54166667, 279.625, 385.875]]))
