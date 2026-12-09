# -*- coding: utf-8 -*-
"""
=============================
Analyze Murdock (1962) Free Recall Data
=============================

This example demonstrates analyzing the classic Murdock (1962) free recall dataset,
which established the serial position effect as a fundamental phenomenon in memory
research. The dataset contains 90 subjects (15 per condition) across 6 experimental
conditions varying in list length (10, 15, 20, 30, or 40 items) and presentation
rate (1 or 2 sec/item). Each subject completed 80 lists (one subject 79). The
six conditions are hosted as six datasets in the Hugging Face repository
contextlab/data and downloaded (once, then cached) with
quail.datasets.load_dataset; they are stacked into one egg here.

Conditions:
- LL10-2s: 10 items, 2 sec/item (15 subjects, 80 lists each)
- LL15-2s: 15 items, 2 sec/item (15 subjects, 80 lists each)
- LL20-1s: 20 items, 1 sec/item (15 subjects, 80 lists each)
- LL20-2s: 20 items, 2 sec/item (15 subjects, 80 lists each)
- LL30-1s: 30 items, 1 sec/item (15 subjects, 80 lists each)
- LL40-1s: 40 items, 1 sec/item (15 subjects, 80 lists each)

We'll analyze recall performance using:
1. Probability of First Recall (PFR) - probability of recalling each position first
2. Lag-CRP - conditional recall probability by temporal lag
3. Serial Position Curve (SPC) - recall probability by encoding position

Reference:
Murdock, B. B. (1962). The serial position effect of free recall. Journal of
Experimental Psychology, 64(5), 482-488. https://doi.org/10.1037/h0045106

"""

# Code source: Contextual Dynamics Laboratory
# License: MIT

import quail
import matplotlib.pyplot as plt


# Download (the first time) and load the six conditions
conditions = {'LL10-2s': 'Murd62a-ll10pr2', 'LL15-2s': 'Murd62a-ll15pr2',
              'LL20-1s': 'Murd62a-ll20pr1', 'LL20-2s': 'Murd62a-ll20pr2',
              'LL30-1s': 'Murd62a-ll30pr1', 'LL40-1s': 'Murd62a-ll40pr1'}
eggs = {condition: quail.datasets.load_dataset(name) for condition, name in conditions.items()}

# Stack them into one egg (shorter lists are padded with empty positions), and
# build subjgroup: the condition of each subject
egg = quail.stack_eggs(list(eggs.values()))
subjgroup = [condition for condition, e in eggs.items() for _ in range(e.n_subjects)]

print(f"Loaded Murdock 1962 data: {egg.n_subjects} subjects, {egg.n_lists} lists per subject")

# Create listgroup for averaging across lists within each subject
listgroup = ['average'] * egg.n_lists

# Create figure with 3 subplots in order: PFR, Lag-CRP, SPC
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# 1. Probability of First Recall - quail's built-in plot with error bars
pfr = egg.analyze('pfr', listgroup=listgroup)
pfr.plot(ax=axes[0], subjgroup=subjgroup, plot_type='subject', legend=True)

# 2. Lag-CRP - use quail's built-in plot with error bars (legend=False)
lagcrp = egg.analyze('lagcrp', listgroup=listgroup)
lagcrp.plot(ax=axes[1], subjgroup=subjgroup, plot_type='subject', legend=False)

# 3. Serial Position Curve - use quail's built-in plot with error bars (legend=False)
spc = egg.analyze('spc', listgroup=listgroup)
spc.plot(ax=axes[2], subjgroup=subjgroup, plot_type='subject', legend=False)

# Configure PFR plot
axes[0].set_title('Probability of First Recall')
axes[0].set_xlabel('Serial Position')
axes[0].set_ylabel('Probability')
axes[0].set_ylim([0, 0.6])

# Configure Lag-CRP plot
axes[1].set_title('Lag-CRP')
axes[1].set_xlabel('Lag')
axes[1].set_ylabel('Conditional Recall Probability')
axes[1].set_xlim([-10, 10])
axes[1].axvline(x=0, color='gray', linestyle='--', alpha=0.5)

# Configure SPC plot
axes[2].set_title('Serial Position Curve')
axes[2].set_xlabel('Serial Position')
axes[2].set_ylabel('Recall Probability')
axes[2].set_ylim([0, 1])

plt.tight_layout()
plt.suptitle('Murdock (1962) Free Recall Data', y=1.02, fontsize=14)
plt.show()

print("\nAnalysis complete!")
