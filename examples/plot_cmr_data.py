# -*- coding: utf-8 -*-
"""
=============================
Analyze Polyn et al. (2009) CMR Data
=============================

This example demonstrates analyzing the Polyn et al. (2009) free recall dataset,
which was used in the development of the Context Maintenance and Retrieval (CMR)
model. The dataset contains behavioral data from 45 subjects who studied lists
of 24 words using either SIZE or ANIMACY encoding tasks. The data are hosted in
the Hugging Face repository contextlab/data and downloaded (once, then cached)
with quail.datasets.load_dataset('PolyEtal09b').

The experiment included three list types:
- Control (size): All items studied using the SIZE task
- Control (animacy): All items studied using the ANIMACY task
- Task shift: the task changed between SIZE and ANIMACY within the list

We'll analyze recall performance using:
1. Probability of First Recall (PFR) - probability of recalling each position first
2. Lag-CRP - conditional recall probability by temporal lag
3. Serial Position Curve (SPC) - recall probability by encoding position
4. Memory Fingerprint - clustering by task and temporal features

Reference:
Polyn, S.M., Norman, K.A., & Kahana, M.J. (2009). A Context Maintenance and
Retrieval Model of Organizational Processes in Free Recall. Psychological
Review, Vol. 116 (1), 129-156. https://doi.org/10.1037/a0014420

"""

# Code source: Contextual Dynamics Laboratory
# License: MIT

from collections import Counter

import quail
import matplotlib.pyplot as plt


# Download (the first time) and load the data
egg = quail.datasets.load_dataset('PolyEtal09b')

print(f"Loaded data: {egg.n_subjects} subjects, up to {egg.n_lists} lists per subject, "
      f"{egg.list_length} items per list")

# Build per-subject listgroups: map each list to its list type ('size',
# 'animacy' or 'task shift'). Lists are mixed within subjects. The practice
# lists (outside the control and task-shift sets) and the empty rows of
# subjects with fewer lists get None, which excludes them from grouped analyses.
listgroup = []
for subj_idx in range(egg.n_subjects):
    lists = egg.meta['lists'][subj_idx]
    listgroup.append([lists[i]['listtype'] if i < len(lists) and lists[i]['in_control_or_shift_set']
                      else None for i in range(egg.n_lists)])

# Count lists per condition (excluding None)
all_conditions = [c for subj in listgroup for c in subj if c is not None]
print(f"Lists per condition: {dict(Counter(all_conditions))}")

# Create a figure with subplots for each analysis
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 1. Probability of First Recall - use quail's built-in plot with error bars
pfr = egg.analyze('pfr', listgroup=listgroup)
pfr.plot(ax=axes[0, 0], plot_type='list', legend=True)

# 2. Lag-CRP - use quail's built-in plot with error bars (legend=False)
lagcrp = egg.analyze('lagcrp', listgroup=listgroup)
lagcrp.plot(ax=axes[0, 1], plot_type='list', legend=False)

# 3. Serial Position Curve - use quail's built-in plot with error bars (legend=False)
spc = egg.analyze('spc', listgroup=listgroup)
spc.plot(ax=axes[1, 0], plot_type='list', legend=False)

# Configure PFR plot
axes[0, 0].set_title('Probability of First Recall')
axes[0, 0].set_xlabel('Serial Position')
axes[0, 0].set_ylabel('Probability')

# Configure Lag-CRP plot
axes[0, 1].set_title('Lag-CRP')
axes[0, 1].set_xlabel('Lag')
axes[0, 1].set_ylabel('Conditional Recall Probability')
axes[0, 1].set_xlim([-10, 10])
axes[0, 1].axvline(x=0, color='gray', linestyle='--', alpha=0.5)

# Configure SPC plot
axes[1, 0].set_title('Serial Position Curve')
axes[1, 0].set_xlabel('Serial Position')
axes[1, 0].set_ylabel('Recall Probability')
axes[1, 0].set_ylim([0, 1])

# 4. Memory Fingerprint - averaged across the lists of each subject
avg_listgroup = [['average' if c else None for c in subj] for subj in listgroup]
fingerprint = egg.analyze('fingerprint', features=['task', 'temporal'],
                          listgroup=avg_listgroup)
fingerprint.plot(ax=axes[1, 1], title='Memory Fingerprint', ylim=[0, 1])
axes[1, 1].set_xlabel('Feature')
axes[1, 1].set_ylabel('Clustering Score')

plt.tight_layout()
plt.suptitle('Polyn et al. (2009) CMR Dataset Analysis', y=1.02, fontsize=14)
plt.show()

print("\nAnalysis complete!")
