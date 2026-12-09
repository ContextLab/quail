"""What is converted: one egg per study, named by the cdl.bib citation key of the
paper the data come from (the Context Lab bibliography).

PARTS: one entry per data file (or struct) of the archive that is read on its own:
which archive and experiment it comes from and the function that reads it.  A study
whose data are in one part is converted from that part alone (the egg has the
part's name).

STUDIES: the studies whose data are in several parts (conditions, groups,
experiments).  Their parts are combined into one egg: parts that hold different
people (between-subject conditions) add subjects; parts that hold the same people
(within-subject conditions) add lists to those subjects.  Every part gets a
condition label (meta['condition'], one per subject: the between-subject factors)
and, where the study has within-subject conditions, a list-group label
(meta['listgroup'], one per list of every subject).  'design' says which, and how
the archive shows it.

EGGS: name -> (archive, experiment) of every egg.  SKIPPED: the experiments that are
deliberately not converted, with the reason."""
import matstruct
import positions
import slfiles
import textblock

# part name -> (archive, experiment, family, loader)
PARTS = {
    'HealKaha16-young': ('HealKaha15', 'PEERS younger adults (PEERS_younger_adults.mat)',
                         'matstruct', matstruct.healkaha15_young),
    'HealKaha16-older': ('HealKaha15', 'PEERS older adults (PEERS_older_adults.mat)',
                         'matstruct', matstruct.healkaha15_older),
    'LohnEtal15-ifr': ('LohnEtal15', 'L13 PEERS immediate free recall (L13_data.mat, data_ifr)',
                       'matstruct', matstruct.lohnas_ifr),
    'LohnEtal15-efr': ('LohnEtal15', 'L13 PEERS externalized free recall (L13_data.mat, data_efr)',
                       'matstruct', matstruct.lohnas_efr),
    'HealEtal14a': ('HealEtal14', 'PEERS sessions 1-14 (HealEtal14.mat)',
                              'matstruct', matstruct.healetal14),
    'HealKaha14': ('HealKaha14', 'PEERS sessions 1-7 (HealKaha13.mat)',
                              'matstruct', matstruct.healkaha14),
    'MillEtal13': ('MillEtal12a', 'free recall of items delivered in a virtual town',
                   'matstruct', matstruct.miller),
    'PolyEtal11-fr': ('PolyEtal11', 'free recall of uncategorized and categorized lists (rec_task 1, 2)',
                     'matstruct', matstruct.polyn2011_fr),
    'PolyEtal11-cued': ('PolyEtal11', 'recall by category of categorized lists (rec_task 3)',
                       'matstruct', matstruct.polyn2011_cued),
    'PolyEtal09b': ('PolyEtal09', 'free recall with size/animacy encoding tasks (data.full)',
                   'matstruct', matstruct.polyn2009a),
    'PolyEtal09a': ('PolyEtalTulv', 'free recall with encoding tasks (esw_data.mat, data.full)',
                   'matstruct', matstruct.polyn2009b),
    'KleiEtal05': ('KleiEtal05', 'multi-trial free recall (FR-V, FR-C) and serial recall (SR)',
                  'matstruct', matstruct.klein),
    'HowaKaha99-exp1-immediate': ('HowaKaha99', 'Exp. 1, immediate free recall (Immed.dat)',
                                  'textblock', textblock.howard1999_exp1_immediate),
    'HowaKaha99-exp1-delayed': ('HowaKaha99', 'Exp. 1, delayed free recall (Delay.dat)',
                                'textblock', textblock.howard1999_exp1_delayed),
    'HowaKaha99-exp2': ('HowaKaha99', 'Exp. 2, continuous-distractor free recall, 4 IPIs (Ltr0-3.dat)',
                        'textblock', textblock.howard1999_exp2),
    'KahaEtal02-exp1-young': ('KahaEtal02', 'Exp. 1, immediate free recall, young adults',
                              'textblock', textblock.kahana2002_exp1_young),
    'KahaEtal02-exp1-older': ('KahaEtal02', 'Exp. 1, immediate free recall, older adults',
                              'textblock', textblock.kahana2002_exp1_older),
    'KahaEtal02-exp2-young': ('KahaEtal02', 'Exp. 2, delayed free recall, young adults',
                              'textblock', textblock.kahana2002_exp2_young),
    'KahaEtal02-exp2-older': ('KahaEtal02', 'Exp. 2, delayed free recall, older adults',
                              'textblock', textblock.kahana2002_exp2_older),
    'HowaEtal07a': ('HowaEtal07', 'free recall of lists with a repeated word (DAJM.dat)',
                   'textblock', textblock.howard2007),
    'ZaroEtal06-exp1': ('ZaroEtal06', 'Exp. 1 (exp1.dat)', 'textblock', textblock.zaromb2006_exp1),
    'ZaroEtal06-exp2-young': ('ZaroEtal06', 'Exp. 2, young adults (exp2_young.dat)',
                              'textblock', textblock.zaromb2006_exp2_young),
    'ZaroEtal06-exp2-older': ('ZaroEtal06', 'Exp. 2, older adults (exp2_older.dat)',
                              'textblock', textblock.zaromb2006_exp2_older),
    'ZaroEtal06-exp3': ('ZaroEtal06', 'Exp. 3 (exp3.dat)', 'textblock', textblock.zaromb2006_exp3),
    'GoloEtal08-young': ('GoloEtal08', 'free and serial recall, young adults',
                         'slfiles', slfiles.golomb2008_young),
    'GoloEtal08-older': ('GoloEtal08', 'free and serial recall, older adults',
                         'slfiles', slfiles.golomb2008_older),
    'LohnKaha14': ('LohnKaha14b', 'PEERS sessions 9-16, recall sequences (data_peers)',
                         'matstruct', positions.lohnas2014_peers),
}
for _label in positions.MURDOCK_LABELS:
    _ll, _pr = _label.split('_')[1], _label.split('_')[3]
    PARTS['Murd62a-ll%spr%s' % (_ll, _pr)] = (
        'LohnKaha14b', 'Murdock (1962), list length %s, presentation-rate label %s (data_for_crp, %s)'
        % (_ll, _pr, _label), 'matstruct', positions.murdock_loader(_label))

REPEAT_CODES = {'matstruct': matstruct.REPEAT_CODES, 'textblock': (), 'slfiles': ()}


def _ipi_label(info):
    return 'ipi%ds' % info['ipi_s']


def _polyn_label(info):
    return {'uncategorized list, free recall': 'fr-uncategorized',
            'categorized list, free recall': 'fr-categorized',
            'categorized list, recall by category': 'cued'}[info['rec_task']]


def _session_trial(trial):
    return (int(trial['info']['session']), int(trial['info']['trial']))


# study name -> experiment, design, how the archive shows the design, and the parts:
# (part name, condition label or None when the study has no between-subject
# conditions, list-group label or function(list info) -> label, or None when the study
# has no within-subject conditions).  'order': key of a stable
# sort of each subject's lists (None: the order of the parts, then of the files).
STUDIES = {
    'Murd62a': dict(
        experiment='Murdock (1962), the six conditions (list length and presentation rate), '
                   'recall sequences only (data_for_crp of compound_cueing_data.mat)',
        design='between',
        evidence='Each condition label of the struct data_for_crp has its own subject numbers '
                 '(1001-1015, 2001-2015, 3001-3015, 4001-4015, 5001-5015 and 6001-6015); no '
                 'subject number occurs in two conditions.',
        parts=[('Murd62a-ll10pr2', 'll10-2s', None), ('Murd62a-ll15pr2', 'll15-2s', None),
               ('Murd62a-ll20pr2', 'll20-2s', None), ('Murd62a-ll20pr1', 'll20-1s', None),
               ('Murd62a-ll30pr1', 'll30-1s', None), ('Murd62a-ll40pr1', 'll40-1s', None)]),
    'KahaEtal02': dict(
        experiment='Exp. 1 (immediate free recall) and Exp. 2 (delayed free recall), young and '
                   'older adults',
        design='between',
        evidence='The archive has one file per experiment and age group (KahaWingJEP.exp1yng, '
                 'exp1old, exp2yng, exp2old .dat); the README describes the two experiments '
                 'separately. The older-adult files share no subject number with any other file. '
                 'The young-adult files of Exp. 1 (subjects 15-46) and Exp. 2 (1-27) share 13 '
                 'numbers, but nothing in the archive says that a number names the same person '
                 'in the two experiments, so they are treated as different people.',
        paper_notes=[
            'Kahana et al. (2002) report the participants of each experiment separately (Exp. 1, '
            'p. 534: 31 younger, 13 men and 18 women, and 28 older adults; Exp. 2, p. 536: 25 '
            'younger, 5 men and 20 women, and 25 older adults) and do not state whether any person '
            'took part in both experiments. The young-adult files of Exp. 1 and Exp. 2 share 13 '
            'subject numbers; whether they name the same people is unresolved.'],
        parts=[('KahaEtal02-exp1-young', 'exp1-young', None),
               ('KahaEtal02-exp1-older', 'exp1-older', None),
               ('KahaEtal02-exp2-young', 'exp2-young', None),
               ('KahaEtal02-exp2-older', 'exp2-older', None)]),
    'ZaroEtal06': dict(
        experiment='Experiments 1-3 (Exp. 2 with young and older adults): free recall of lists '
                   'with items repeated across lists',
        design='between',
        evidence='The archive has one file per experiment and group (exp1.dat, exp2_young.dat, '
                 'exp2_older.dat, exp3.dat), and the subject numbers restart in each file (0-99, '
                 '0-62, 0-41, 1-28), so they are positions in a file, not identifiers of people. '
                 'Whether a person took part in more than one experiment cannot be established '
                 'from the archive; the four groups are treated as different people.',
        paper_notes=[
            'Zaromb et al. (2006) report a separate sample for each experiment (Exp. 1, p. 795: 100 '
            'undergraduates; Exp. 2, p. 797: 63 students and 42 older adults; Exp. 3, p. 799: 28 '
            'undergraduates) and do not state whether any person took part in more than one '
            'experiment.'],
        parts=[('ZaroEtal06-exp1', 'exp1', None), ('ZaroEtal06-exp2-young', 'exp2-young', None),
               ('ZaroEtal06-exp2-older', 'exp2-older', None), ('ZaroEtal06-exp3', 'exp3', None)]),
    'HowaKaha99': dict(
        experiment='Exp. 1 (immediate and delayed free recall) and Exp. 2 (continuous-distractor '
                   'free recall with 4 inter-presentation intervals)',
        design='mixed',
        evidence='Exp. 1: the same 62 subject numbers are in Immed.dat and Delay.dat, all in '
                 'session 1, and the trial numbers of the two files interleave within a subject '
                 '(e.g. subject 100: delayed trials 3-6, immediate 7, delayed 8-9, ...), so '
                 'immediate and delayed recall are within subject. Exp. 2: the four interval files '
                 'Ltr0-3.dat hold the same 16 subjects, whose session and trial numbers interleave '
                 '(README: the IPI conditions of one experiment), so the intervals are within '
                 'subject. Exp. 1 and Exp. 2 are different experiments of the README; two subject '
                 'numbers occur in both, which the archive does not explain, and the two '
                 'experiments are treated as different people.',
        paper_notes=[
            'Howard & Kahana (1999), Exp. 1 (p. 927): "Sixty-three Brandeis undergraduates '
            'participated"; the archive holds 62 subjects, and neither the paper nor the archive '
            'gives a reason for the difference.',
            'Exp. 1 (p. 928): "Participants were given 25 lists, with conditions randomized within '
            'participant after the first two practice trials." The archive has trial numbers 3-25 '
            'only (no subject has trial 1 or 2), so the two practice trials are not in the data. '
            "Each subject's lists are ordered by trial number, so immediate and delayed lists "
            'interleave as they were run.',
            'Subject 109 of Exp. 1 has trial 18 in both Immed.dat and Delay.dat, with the same '
            'presented list and the same responses; the archive does not say which condition it '
            'belongs to, so both copies are left out (no other trial is dropped).',
            'Exp. 2 (p. 930): 16 participants in 10 sessions, "15 trials in a 1-hr session"; '
            'data of the trial session were excluded by the authors. Lists are ordered by session, '
            'then trial number.'],
        parts=[('HowaKaha99-exp1-immediate', 'exp1', 'immediate'),
               ('HowaKaha99-exp1-delayed', 'exp1', 'delayed'),
               ('HowaKaha99-exp2', 'exp2', _ipi_label)],
        order=_session_trial),
    'GoloEtal08': dict(
        experiment='free and serial recall, young and older adults; practice lists included',
        design='between',
        evidence='The archive has a folder per age group (young/, older/) with one file per '
                 'subject (sub<number>.sl); the subject numbers of the two folders do not overlap.',
        parts=[('GoloEtal08-young', 'young', None), ('GoloEtal08-older', 'older', None)]),
    'HealKaha16': dict(
        experiment='PEERS, younger and older adults: free recall of word lists',
        design='between',
        evidence='The archive has one file per age group (PEERS_younger_adults.mat, '
                 'PEERS_older_adults.mat) and a subject list for each; the PEERS subject numbers '
                 'of the two groups do not overlap.',
        parts=[('HealKaha16-young', 'young', None), ('HealKaha16-older', 'older', None)]),
    'LohnEtal15': dict(
        experiment='PEERS, immediate free recall and externalized free recall (L13_data.mat)',
        design='between',
        evidence='The two tasks are separate structs of L13_data.mat (data_ifr, data_efr); their '
                 'PEERS subject numbers do not overlap (51 subjects 210-291 and 92 subjects '
                 '63-209).',
        parts=[('LohnEtal15-ifr', 'ifr', None), ('LohnEtal15-efr', 'efr', None)]),
    'PolyEtal11': dict(
        experiment='categorized and uncategorized lists: free recall and recall by category',
        design='within',
        evidence='All lists are rows of one struct whose subject field is "a unique subject '
                 'identifier" (README); each of the 23 subjects has free-recall lists (rec_task 1 '
                 'and 2) and recall-by-category lists (rec_task 3), interleaved in the same '
                 'sessions.',
        paper_notes=[
            'Polyn et al. (2011, p. 767): sessions 2 and 3 had "four trials of uncategorized free '
            'recall, five trials of categorized free recall, and five trials of '
            'recall-by-category", intermixed in a pseudorandom order. The list-group labels follow '
            "the archive's rec_task: 1 = 'fr-uncategorized', 2 = 'fr-categorized', 3 = 'cued'."],
        parts=[('PolyEtal11-fr', None, _polyn_label), ('PolyEtal11-cued', None, _polyn_label)],
        order=_session_trial),
}

_IN_STUDY = {part: study for study, s in STUDIES.items() for part, _, _ in s['parts']}

# egg name -> (archive, experiment), in the order of PARTS
EGGS = {}
for _name, _part in PARTS.items():
    _study = _IN_STUDY.get(_name)
    if _study is None:
        EGGS[_name] = _part[:2]
    elif _study not in EGGS:
        EGGS[_study] = (_part[0], STUDIES[_study]['experiment'])

# (archive, experiment, reason)
SKIPPED = [
    ('HealKaha15', 'KahaEtal02_iy.mat / KahaEtal02_io.mat',
     'Struct copies of Kahana et al. (2002) Exp. 1, which is converted from the original '
     'KahaEtal02 archive (33 lists per subject there, 30 here). pres_itemnos and pres_indices '
     'disagree in a few cells and the file does not say which is right.'),
    ('HealKaha15', 'PEERS_*_recog.mat', 'Recognition data, not recall.'),
    ('LohnEtal15', 'K02_data.mat',
     'Struct copy of Kahana et al. (2002) Exp. 1 younger adults (see KahaEtal02); `intrusions` '
     'holds an undocumented code -2 (43 cells).'),
    ('LohnEtal15', 'J08_data.mat (list-before-last)',
     'No `recalls` field: responses are split over recalls_target / recalls_interv with zeros '
     'inside the sequence, rec_itemnos holds an undocumented -999 (879 cells), and the task codes '
     'are only inferred from a help header. Not converted rather than guessed.'),
    ('LohnEtal15', 'L67_data.mat', 'Not recall sequences (summary proportions only).'),
    ('GoloEtal08', 'older subject 267',
     'sub267.words (the presented lists) is missing from the archive.'),
    ('KahaHowa05', 'all files (sp1, sp2L/M/S, sp3L/M/S; sp2, sp2A, sp2all, sp3, sp3all)',
     'No README. Each list presents 20 or 30 items three times (60 or 90 tokens on line 2) and '
     'line 3 codes responses as 1-20 / 1-30. In the massed files (sp2M, sp3M) that number is the '
     "item's rank in order of first presentation for every response, but in the spaced files it is "
     'not (sp2L 527 of 3,352 responses, sp2S 2,444 of 3,820, sp1 5,459 of 9,241), nor is it a token '
     'index, so what the code refers to is unknown there. The condition codes (0, 1, 10, 11, 20, 21 '
     'in sp1; L/M/S) are undocumented and line 5 holds corrupt times (negative, 4.29e9). Not '
     'converted rather than guessed.'),
    ('KahaEtal10', 'spin-list serial learning (.sl, .par, .gbk)',
     'Multi-trial serial learning to criterion, not free recall. The base (0 or 1) of the .sl word '
     'index is not documented, and the presentation order of every study trial of a spin list has '
     'to be rebuilt from lists.NNN and startingposition.NNN, whose formats the README does not '
     'describe. Not converted in this pass.'),
    ('PEERS', 'raw session logs (ltpFR)', 'Out of scope of this pass (raw logs; see README.md).'),
    ('KahaEtal05', 'expt1, expt2 raw per-list files',
     'Out of scope of this pass (undocumented raw files; see README.md).'),
    ('KahaJaco00', 'kj2000.txt', 'Out of scope of this pass (serial learning of letter lists; see README.md).'),
    ('MurdKaha93b', 'rcmt16.txt', 'Recognition data, not recall.'),
    ('LohnKaha14b', 'data_for_crp: PolyEtal09, SedeEtal06, semFR, taskFR, taskFR2 labels; data_for_crl',
     'Compilations of other experiments, positions only (data_for_crl adds times for a subset of '
     'subjects). Subject numbers are re-coded, there is no README, and one row has a 0 inside the '
     'response sequence. PolyEtal09 is converted from its own archive; the others were left out of '
     'this pass.'),
]
