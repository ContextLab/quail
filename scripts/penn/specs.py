"""One entry per egg, named <cdl.bib citation key>[-<label>] (the key of the
paper the data come from in the Context Lab bibliography, cdl.bib, plus a short
lower-case label when one paper has several datasets).

One entry per egg: which archive and experiment it comes from and the
function that reads it.  Also the experiments that are deliberately not
converted, with the reason."""
import matstruct
import positions
import slfiles
import textblock

# name -> (archive, experiment, family, loader, repeat codes of the raw data)
EGGS = {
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
    EGGS['Murd62a-ll%spr%s' % (_ll, _pr)] = (
        'LohnKaha14b', 'Murdock (1962), list length %s, presentation-rate label %s (data_for_crp, %s)'
        % (_ll, _pr, _label), 'matstruct', positions.murdock_loader(_label))

REPEAT_CODES = {'matstruct': matstruct.REPEAT_CODES, 'textblock': (), 'slfiles': ()}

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
