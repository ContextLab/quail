# -*- coding: utf-8 -*-
"""
=============================
Plot Lag-CRP
=============================

This example plots a Lag-CRP as described in Kahana (1996).
Given the recall of a stimulus in position n, this plot shows the probability of
recalling next the stimulus from position n + lag, for each lag.

"""

# Code source: Contextual Dynamics Laboratory
# License: MIT

# import
import quail

# load data
egg = quail.load('example')

# analyze and plot
fegg = egg.analyze('lagcrp', listgroup=['average']*8)

fegg.plot(title='Lag-CRP')
