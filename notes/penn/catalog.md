# Penn Computational Memory Lab data archive: free-recall / serial-recall datasets

Compiled 2026-12-08 from the Wayback snapshot of the "Data Archive" page (`snap.html`). The live host
`memory.psych.upenn.edu` timed out (15 s) on the single probe made at the start, so every file below came from the
Wayback Machine raw (`id_`) copy. All archives passed `gzip -t`, were listed before unpacking (no absolute paths, no `..`),
and were unpacked with Python `tarfile` (`filter="data"`). Every `.mat` file is MATLAB v5 (none is v7.3/HDF5) and loads with
`scipy.io.loadmat`. Field tables give `name dtype (shape)` as returned by `loadmat(squeeze_me=True, struct_as_record=False)`.

Conventions used below: "trial" = one study list + its recall period = one row. "Standard struct" = the Penn
behavioral-toolbox layout: one row per trial, `recalls` holds 1-based serial positions in output order, right-padded with 0.

Shared observations for the standard struct (verified in every file where the fields exist):

- padding is always trailing 0 (no 0 before the last response, except 1 row in the LohnKaha14b compilations);
- `recalls == -1` marks every intrusion; `intrusions` (same shape) tells the kind: `-1` extra-list, `n > 0` prior-list from n lists back, `0` otherwise;
- repeats are NOT specially marked unless stated: the same positive serial position simply appears again in the row
  (the READMEs say "-2 corresponds to a repetition", but -2 occurs only in PolyEtal09 and PolyEtalTulv);
- `rec_itemnos` at an extra-list intrusion is `-1` when the word is outside the pool, otherwise the pool index of the intruded word; padding is 0;
- word-pool indices are 1-based.

## PEERS

- Citation (as on the page): The entirety of the PEERS 1-3 behavioral dataset is available here.
- Page link: `https://memory.psych.upenn.edu/files/PEERS.data.tgz`
- Fetched from: `http://web.archive.org/web/20221017032043id_/https://memory.psych.upenn.edu/files/PEERS.data.tgz`
- Wayback timestamp: 20221017032043 (2022-10-17 03:20:43 UTC)
- Size: 102959753 bytes; sha256 `45a25dc3a76d1f2fcfcc819999b7ba071f355a1f313468d4e4176099a35765d3`
- Task: free recall (immediate, delayed, continual-distractor, externalized) + final free recall + recognition; raw session logs
- Main format: raw text logs (.log/.par)

- Files: 120,119 tar members; `ltpFR/README.txt` (3,256 B), `ltpFR/ltpFR_lsa.mat` (`lsa` float64 1638x1638, 6548 NaN),
  `ltpFR/PEERS_older_adult_subject_list.txt` (38 subject numbers), then `ltpFR/LTPnnn/session_k/` for 238 subjects (LTP063..LTP300).
- Format: raw per-session text logs, not a struct. No word-pool file is included (words appear as strings in the logs; item numbers 1..1638 index the LSA matrix. The same 1638-word pool is shipped as `ltpFR_wp.txt` in HealEtal14 and HealKaha14).
- Sessions: 234 subjects have 20 session dirs (`session_0`..`session_19`), 2 have 21, 2 have 22 (extra `session_20` or `*_backup`/`*_bkup` dirs). 1,161 of the session dirs have no `session.log` (3,605 logs present), so many sessions are empty.
- Per session: `N.par` (N = 0..15, one per free-recall list; 52,841 files), `rN.par` (recognition; 52,807), `ffr.par` (final free recall; 1,998), `session.log`, `math.log`; 94 `LTPnnn_efrForm.log`.
- Lists per session with FR_PRES events: 16 (2,344 sessions), 12 (1,091), 14 (166), 13 (2), 8 (1), 3 (1). Numbered `.par` files: sessions 0-6 have 16; session 7 has 14; sessions 8-13 have 12; sessions 14-15 have 12 or 16; sessions 16-19 have 16 (the remaining session dirs have none). List length 16 (52,956 lists; one list with 3 items).
- `session.log`: tab-separated. README: "1 - clock time 2 - NA 3 - event type 4 - list number 5 - word string 6 - word number (corresponds to 1:1638 in word pool) 7 - task 8 - response 9 - RT". FR_PRES rows have 12 columns (e.g. `1297283143161 1 FR_PRES 0 PIE 1062 -1 -1 -1297283143161 white ../fonts/Verdana.ttf upper`). Column 7 task values: `0` (348,587), `1` (348,536), `-1` (150,176); the meaning (0 = size, 1 = animacy, -1 = no task) is taken from the HealEtal14/HealKaha15 READMEs, not stated in this README. List number is 0-based.
- Event types seen: RECOG_PRES, RECOG_CR_PRES, RECOG_FEEDBACK, FR_PRES, DISTRACTOR (sessions 7-15 only), REC_START, REST, REJECT (sessions 14-19 only), SLOW_MSG, KEY_MSG, B, E, SESS_START, RECOG_START, RECOG_END, SESS_END, REST_REWET, FFR_START, MATH_TOTAL_SCORE.
- Recalls: `N.par`, 3 tab-separated columns: time in ms from the start of the recall period, item number (1..1638), word string. Item number `-1` = not a pool word: 33,648 such rows, of which 26,380 have the word `VV` (vocalization), 112 `[???]`, the rest are intruded words spelled out. Prior-list intrusions and repeats are NOT marked; they must be derived by comparing with the presented lists. Recall-termination time is not in the .par.
- Conditions (task/no-task, distractor durations, externalized recall in sessions 14-19): must be derived from the log events; distractor durations are not in a dedicated field. How DISTRACTOR rows map to durations: unclear (not inspected in detail).
- Older adults: listed in `PEERS_older_adult_subject_list.txt` (38 numbers).
- Recall times: yes, ms from recall onset.
- Licence/terms: none in the archive. README says only: "Send word if you find anything weird or out of sorts with the data, or the explanation of the organization of the data!"

## HealKaha15

- Citation (as on the page): Healey, M. K. and Kahana, M. J. (2016). A four-component model of age-related memory change. Psychological Review, 123 (1), 23–69. ( pdf, supplemental, data, code )
- Page link: `https://memory.psych.upenn.edu/files/pubs/HealKaha15.data.tgz`
- Fetched from: `http://web.archive.org/web/20240727123237id_/https://memory.psych.upenn.edu/files/pubs/HealKaha15.data.tgz`
- Wayback timestamp: 20240727123237 (2024-07-27 12:32:37 UTC)
- Size: 25749845 bytes; sha256 `8d02cdac3fcf0c5c06e0a8670df90ee8a7349eb2b7975ef8d6647a30f25c5501`
- Task: free recall (PEERS younger/older; Kahana et al. 2002 immediate FR younger/older)
- Main format: .mat v5 standard struct

- Files (HealKaha15.data/): `README.txt` 4,788 B; `KahaEtal02_iy.mat` 52,250; `KahaEtal02_io.mat` 47,246; `KahaEtal02LSA.mat` 1,747,974 (`LSA` 480x480); `PEERS_younger_adults.mat` 333,529; `PEERS_older_adults.mat` 72,282; `PEERS_younger_adults_recog.mat` 4,955,320 and `PEERS_older_adults_recog.mat` 1,196,558 (recognition, out of scope: `recog_struct` array of structs with type, itemno, recog_resp, subject, session, studytrial, recalled); `PEERS_LSA.mat` 19,644,076 (`LSA` 1638x1638); two subject-list text files.
- Main structure: variable `data` in each free-recall file (standard struct).
- `PEERS_younger_adults.mat` (3,744 trials, 156 subjects x 24 trials, sessions 2..7, 4 trials per session) and `PEERS_older_adults.mat` (912 trials, 38 subjects x 24): `subject uint16 (T,)`, `session uint8 (T,)`, `rec_itemnos int16 (T,56)`, `recalls int16 (T,56)` values -1..16, `times int32 (T,56)`, `intrusions int16 (T,56)` values -1..15, `list_length` scalar 16, `pres_indices uint16 (T,16)` values 1..1638. Note the presented items are in `pres_indices` (the README calls the field `pres_itemnos`); there is no `listtype` field in these two files although the README describes one.
- `KahaEtal02_iy.mat` (900 trials, 30 subjects x 30) and `KahaEtal02_io.mat` (840 trials, 28 subjects x 30): `list_length` scalar 10, `subject`, `recalls int16 (T,16)`, `rec_itemnos int16 (T,16)` (-99..490), `intrusions int16 (T,16)`, `pres_itemnos uint16 (T,10)` (1..480), `times uint16 (T,16)`, `pres_indices uint16 (T,10)` (differs from `pres_itemnos` in a few cells, e.g. row 2 col 2: 293 vs 419; which is correct: unclear), `not_pres_indices uint16 (30 or 28, 10)` (undocumented), `session` (all 1).
- Presented items: pool indices only. PEERS pool file is not in this archive (1638 words; see HealEtal14 `ltpFR_wp.txt`). KahaEtal02 pool (480 words) is not in this archive either (see KahaEtal02 `KahaWingJEP.pool`).
- Recalls: standard. Repeats unmarked (PEERS young 1,084, older 657 repeated positions). In the KahaEtal02 files extra-list intrusions out of pool have `rec_itemnos == -99`, and some `recalls == -1` cells have `intrusions == 0` (io: 30, iy: 144), i.e. intrusion kind not coded there.
- Times: ms from recall onset in the PEERS files (max ~75,000; 3 negative values in the younger file). In the KahaEtal02 files `times` is cumulative ms (max 45,000) with a few within-row decreases (io 7, iy 1).
- Licence/terms: none. README text: "Refer to this manuscript for the methods of the experiment, and description of the analyses that we carried out on these data." and "Send word if you find anything weird or out of sorts with the data, or the explanation of the organization of the data!"

## LohnEtal15

- Citation (as on the page): Lohnas, L. J., Polyn, S. M., and Kahana, M. J. (2015). Expanding the scope of memory search: Modeling intralist and interlist effects in free recall. Psychological Review, 122 (2), 337–363. ( pdf, data, model, errata )
- Page link: `https://memory.psych.upenn.edu/files/pubs/LohnEtal15.data.tgz`
- Fetched from: `http://web.archive.org/web/20190615233225id_/http://memory.psych.upenn.edu/files/pubs/LohnEtal15.data.tgz`
- Wayback timestamp: 20190615233225 (2019-06-15 23:32:25 UTC)
- Size: 13381333 bytes; sha256 `9efc8790c54a876533f6eac717bfad209c3b1553114e29435edabb43abb1715a`
- Task: free recall (K02 immediate FR; L13 PEERS IFR and externalized FR; J08 list-before-last; L67 not recall data)
- Main format: .mat v5 structs (4 files)

- The archive unpacks to `LohnEtal14.data/` (the 2015 link serves the same bytes as `LohnEtal14.data.tgz`, same CDX digest). `README_data.txt` says only: "For a complete description of these data and how to simulate them with CMR2, please see the README.txt file in the CMR2 model folder." That README was fetched separately from `LohnEtal15.model.tgz` (Wayback 20190615233310, sha256 5db30bf00608640ba6e3bfc55f925b9ce83076c21a43ef12eb4197934fb0a65a, 50,842 B; only README.txt and three .m help headers were extracted to `unpacked/LohnEtal15_model/`). It names files "XY_data.mat" where "X is the first letter of the last name of the first author of the article from which the data was originally reported, and Y is the last two digits of the year".
- `K02_data.mat` (27,607 B), `data`: Kahana et al. 2002 younger adults, immediate free recall. 900 trials, 30 subjects x 30, list length 10. Fields: `list_length` 10, `subject uint8`, `recalls int16 (900,16)`, `rec_itemnos int16 (900,16)`, `intrusions int16 (900,16)` range -2..25, `pres_itemnos uint16 (900,10)` 1..480, `session` (all 1). `intrusions == -2` occurs 43 times (all at `recalls == -1`; meaning undocumented: unclear). No times.
- `L13_data.mat` (716,854 B): two structs from PEERS. `data_ifr`: 3,264 trials, 51 subjects x 64 trials, sessions 17..20, standard fields `list_length` 16, `pres_itemnos uint16 (T,16)`, `rec_itemnos int16 (T,60)`, `recalls int16 (T,60)`, `intrusions int16 (T,60)`, `subject uint16`, `session uint8`. `data_efr` (externalized free recall): 7,360 trials, 92 subjects x 80, sessions 16..20, same fields plus `rejected float64 (T,60)`: 1 = response rejected by the participant, NaN = response not rejected, 0 = padding (5,855 rejected correct items, 13,444 rejected intrusions). No times.
- `J08_data.mat` (119,106 B), `data`: list-before-last paradigm (Jang & Huber 2008, per the naming rule; the README does not spell the name out). 2,544 trials, 106 subjects x 24. `pres_itemnos float64 (2544,24)` NaN-padded for 6-item lists; `list_length uint8 (2544,)` 6 or 24; `task uint8` 0/1 (per `prop_target.m`: "Task Between Lists: pause / recall"; 1 = recall between lists, inferred from `task_ind = logical(tasks)`); `rec_itemnos int16 (2544,28)` with -999 (879 cells; meaning undocumented, presumably non-target responses) and 0 padding; `recalls_target uint8 (2544,28)` and `recalls_interv uint8 (2544,28)`: serial position in the target list / intervening list, 0 elsewhere, so zeros occur inside a response sequence. No `recalls`, no `intrusions`, no `session`, no times.
- `L67_data.mat` (5,833 B), `data`: not recall data in the usual sense: 4,800 rows, 200 subjects x 24, `list_length` 3, `pres_itemnos uint8 (4800,3)`, `is_pi`, `plotted_pi (16,)`, `plotted_co (16,)` (summary proportions), no recall fields.
- LSA files: `K02_LSA.mat` 480x480, `L13_LSA.mat` float32 1638x1638, `J08_LSA.mat` 360x360, `L67_LSA.mat` 72x72 (values 0.05/0.9 only). No word-string pools in the archive.
- Licence/terms: none found in the data archive or in the model README sections read.

## HealEtal14

- Citation (as on the page): Healey, M. K., Crutchley, P., and Kahana, M. J. (2014). Individual differences in memory search and their relation to intelligence. Journal of Experimental Psychology: General, 143 (4), 1553–1569. ( pdf, data )
- Page link: `https://memory.psych.upenn.edu/files/pubs/HealEtal14.data.tgz`
- Fetched from: `http://web.archive.org/web/20240422204540id_/https://memory.psych.upenn.edu/files/pubs/HealEtal14.data.tgz`
- Wayback timestamp: 20240422204540 (2024-04-22 20:45:40 UTC)
- Size: 27105577 bytes; sha256 `409f7435f1a177682351f2031c95d3d57a3227cb19ec884509e0a6ba526644fc`
- Task: free recall (PEERS)
- Main format: .mat v5 standard struct

- Files (HealEtal14.data/): `HealEtal14.mat` 7,574,969 B (main); `ltpFR_lsa.mat` 19,644,075 (`lsa` 1638x1638); `ltpFR_wp.txt` 11,300 B (1,638 upper-case words, one per line, 1-based: line 1 = ABDOMEN); `README.txt` 3,205; `subjects.txt` (141 numbers).
- `data` (27,198 trials, 141 subjects; 127 subjects have 198 trials over 14 sessions, others 112-186; session/subject blocks hold 16, 14 or 12 trials): `subject uint16 (T,)` 63..265; `session uint8 (T,)` 1..14; `pres_items object (T,16)` word strings; `pres_itemnos uint16 (T,16)` 1..1638; `rec_items object (T,56)`; `rec_itemnos int16 (T,56)` -1..1638; `recalls int16 (T,56)` -1..16; `times int32 (T,56)`; `intrusions int16 (T,56)` -1..15; `listLength` scalar 16. Also top-level variable `fsiq float64 (141,)` (IQ, 40 NaN).
- No `listtype` field although the README lists one ("-1 = items studied with no encoding task (control), 0 = all items studied using the SIZE task, 1 = all items studied using ANIMACY task, 2 = task-shift list"); conditions (task, distractor) are therefore not coded in this file.
- Recalls: standard; 6,072 unmarked repeats; 2,927 PLI, 5,069 XLI (1,031 out of pool, `rec_itemnos` -1).
- Times: ms from recall onset, non-decreasing within rows; 8 negative values (min -98).
- Licence/terms: none. Same "Refer to this manuscript ..." / "Send word ..." text as above.

## HealKaha14

- Citation (as on the page): Healey, M. K. and Kahana, M. J. (2014). Is memory search governed by universal principles or idiosyncratic strategies? Journal of Experimental Psychology: General, 143 (2), 575–596. ( pdf, data )
- Page link: `https://memory.psych.upenn.edu/files/pubs/HealKaha14.data.tgz`
- Fetched from: `http://web.archive.org/web/20240727121923id_/https://memory.psych.upenn.edu/files/pubs/HealKaha14.data.tgz`
- Wayback timestamp: 20240727121923 (2024-07-27 12:19:23 UTC)
- Size: 23181268 bytes; sha256 `f6239bea3c5b08001fbbee89673de0c6f0a98b8dd232819fdb401665a602b206`
- Task: free recall (PEERS, sessions 1-7)
- Main format: .mat v5 standard struct

- Files (HealKaha14.data/): `HealKaha13.mat` 3,581,264 B (main; note the file name says 13); `ltpFR_lsa.mat`, `ltpFR_wp.txt` (byte-identical to the HealEtal14 copy), `README.txt` 3,175, `subjects.txt` (125 lines `LTPnnn`; the struct has 126 subjects).
- `data` (14,112 trials = 126 subjects x 112 = 7 sessions x 16 lists): `subject uint8` 63..244; `session uint8` 1..7; `pres_items object (T,16)`; `pres_itemnos uint16 (T,16)`; `rec_items object (T,56)`; `rec_itemnos int16 (T,56)`; `recalls int16 (T,56)`; `intrusions int16 (T,56)`; `list_length` scalar 16; `listtype int16 (T,)` values -1, 0, 1, 2 (README: "-1 = items studied with no encoding task (control), 0 = all items studied using the SIZE task, 1 = all items studied using ANIMACY task, 2 = task-shift list").
- No `times` field (no recall times) and no per-item task field (`pres_task` absent), so within-list task of shift lists is not recoverable from this file.
- Recalls: standard; 4,076 unmarked repeats; 1,451 PLI; 2,697 XLI.
- Licence/terms: none.

## LohnKaha14b

- Citation (as on the page): Lohnas, L. J. and Kahana, M. J. (2014). Compound cuing in free recall. Journal of Experimental Psychology: Learning, Memory and Cognition, 40 (1), 12–24. ( pdf, data )
- Page link: `https://memory.psych.upenn.edu/files/pubs/LohnKaha14b.data.tgz`
- Fetched from: `http://web.archive.org/web/20190615234021id_/http://memory.psych.upenn.edu/files/pubs/LohnKaha12a.data.tgz` (ALTERNATE NAME: page links `/files/pubs/LohnKaha14b.data.tgz`, which has no capture)
- Wayback timestamp: 20190615234021 (2019-06-15 23:40:21 UTC)
- Size: 401062 bytes; sha256 `288f68757972f51509acc5f4d3ef3ff25fb6b64b12beb0b0fc1ddcf7b8d0cebf`
- Task: free recall, recall sequences only (PEERS + compilation incl. Murdock 1962)
- Main format: .mat v5, 3 structs, positions only

- The page link `LohnKaha14b.data.tgz` has no capture; the file fetched is the alternate name `LohnKaha12a.data.tgz` from `cdx_pubs.txt` (unpacks to `LohnKaha12a.data/`). `subjects.txt` there begins "The following is a list of the subject numbers of the PEERS participants included in the analyses for this paper:". That it is the dataset for Lohnas & Kahana (2014) is inferred from the file names (`compound_cueing_data.mat`); could not verify against the live page.
- Files: `compound_cueing_data.mat` 418,406 B; `subjects.txt` 709 B. No README, no word pool, no item identities at all.
- Three structs:
  - `data_peers` (8,124 trials, 108 subjects; 72, 84 or 96 trials each; sessions 9..16): `subject uint8`, `session uint8`, `recalls int16 (T,56)`, `list_length` 16, `distractor uint16 (T,)` and `final_distractor uint16 (T,)` in {0, 8000, 16000} (presumably ms of within-list and end-of-list distractor; units not documented). Combinations (distractor, final): (0,0) 1,354; (0,8000) 2,031; (8000,8000) 2,031; (0,16000) 1,354; (16000,16000) 1,354.
  - `data_for_crl` (4,463 trials, 122 subjects): `recalls int16 (T,41)`, `subject uint16`, `session uint8`, `list_lengths uint8` {15,16,24}, `rec_times float64 (T,41)` (ms, max 89,721, 3 NaN), `expt object (T,)` labels: PolyEtal09Experiment_All (22 subj, 359 trials, LL 24), SedeEtal06Experiment_All (42, 2,016, LL 15), semFRExperiment_All (27, 1,296, LL 16), taskFR2_LTPExperiment_All (9, 270, LL 24), taskFR_LTPExperiment_All (22, 522, LL 24).
  - `data_for_crp` (12,858 trials, 260 subject ids): `recalls int16 (T,41)`, `subject`, `list_lengths` {10,15,16,20,24,30,40}, `session`, `expt`: Murd62LL_10_PR_2, LL_15_PR_2, LL_20_PR_2, LL_20_PR_1, LL_30_PR_1, LL_40_PR_1 (15 subjects and ~1,200 trials each: the six Murdock 1962 conditions), plus the five experiments above with more subjects (42, 48, 27, 18, 35).
- Recalls: serial positions, -1 = intrusion (kind not coded: there is no `intrusions` field), 0 padding, repeats unmarked. Subject numbers may collide across `expt` labels: unclear.
- Times: only `data_for_crl.rec_times`.
- This is the only fetched copy of Murdock (1962) recall sequences (positions only, no items, no times).
- Licence/terms: none.

## MillEtal12a

- Citation (as on the page): Miller, J. F., Lazarus, E., Polyn, S. M., and Kahana, M. J. (2013). Spatial clustering during memory search. Journal of Experimental Psychology: Learning, Memory and Cognition, 39 (3), 773–781. ( pdf, data )
- Page link: `https://memory.psych.upenn.edu/files/pubs/MillEtal12a.data.tgz`
- Fetched from: `http://web.archive.org/web/20190615235201id_/http://memory.psych.upenn.edu/files/pubs/MillEtal12a.data.tgz`
- Wayback timestamp: 20190615235201 (2019-06-15 23:52:01 UTC)
- Size: 738789 bytes; sha256 `cfb1e69eb9f40e278f688aa8918e9e43a4d4e1139b272f819d9edb0b300102e9`
- Task: free recall of items delivered in a virtual town
- Main format: .mat v5 standard struct + extras

- Files: `MillEtal12a.mat` 749,208 B; `README.txt` 4,502 B (field descriptions only).
- `data` (382 trials, 14 subjects: 13 x 29 trials over 4 sessions, 1 x 5): `subject uint8` 40..60; `subjid object` ('LTP040'); `session uint8` 0..3 (README says "either 2 or 3"); `pres_items object (382,16)` strings such as 'CHOCOLATE_CHIPS'; `pres_itemnos uint16 (382,16)` 1..381; `rec_items object (382,25)`; `rec_itemnos float64 (382,25)` (10 NaN); `recalls int16 (382,25)`; `times int32 (382,25)`; `intrusions int16 (382,25)` -1..5; `listLength` 16; `pres_storeno uint8 (382,16)` 1..19; `rec_storeno uint8 (382,25)` 0..19; sub-structs `pres` and `rec` (fields subject, session, trial, type, serialPos, item, store, storeX, storeY, presX, presY, itemno, recalled, intruded, finalrecalled, rectime, intrusion, mstime, msoffset, eegfile, eegoffset, artifactMS), `ffr` (final free recall, one row per session) and `sr` (store recall).
- Items are delivered objects in a virtual town; README: "data.pres_itemnos : The presented word, in text" (the description is swapped; `pres_items` is the text). No separate pool file (strings are in the struct).
- Recalls: standard; 130 unmarked repeats; 112 PLI, 101 XLI.
- Times: "how many milliseconds after the onset of the recall period" (max 89,521).
- Extra per-item features: store name and location id, store x/y, participant x/y at presentation.
- Licence/terms: none.

## PolyEtal11

- Citation (as on the page): Polyn, S. M., Erlikhman, G., and Kahana, M. J. (2011). Semantic cuing and the scale-insensitivity of recency and contiguity. Journal Experimental Psychology: Learning, Memory and Cognition, 37 (3), 766-775. ( pdf, data )
- Page link: `https://memory.psych.upenn.edu/files/pubs/PolyEtal11.data.tgz`
- Fetched from: `http://web.archive.org/web/20190616000051id_/http://memory.psych.upenn.edu/files/pubs/PolyEtal11.data.tgz`
- Wayback timestamp: 20190616000051 (2019-06-16 00:00:51 UTC)
- Size: 500551 bytes; sha256 `f60a2cc2dd15d759824edb199ebb725f694ae34ffb37d735b216b5567c233d56`
- Task: free recall and recall-by-category of categorized lists
- Main format: .mat v5 standard struct (strings)

- Files: `PolyEtal11_JEPLMC/PolyEtal11_JEPLMC_data.mat` 489,718 B; `README.txt` 3,775 B; plus a stray `.svn/` directory (104 `text-base/<category>.txt.svn-base` files with the category exemplar lists, e.g. `fruit.txt.svn-base`: STAR FRUIT, HONEYDEW, ...). README mentions `tfr_wp` and `sem_mat` but neither is in the archive.
- `data` (633 trials, 23 subjects with 26-28 trials each, sessions 2 and 3, trial 1..14): `subject uint8` 21..45; `session`; `trial`; `pres_catnos uint8 (633,24)` 1..52; `rec_task uint8` 1/2/3 ("1 = uncategorized list, free recall 2 = categorized list, free recall 3 = categorized list, recall-by-category"); `taskcatno float64 (633,3)`; `task_cat object (633,3)`; `rec_catnos float64 (633,49)`; `times int32 (633,49)`; `intrusions int16 (633,49)`; `recalls int16 (633,49)` -1..24; `pres_cat object (633,24)`; `rec_cat object (633,49)`; `rec_period uint8 (633,49)` 0..3; `listLength uint8 (633,)` all 24; `pres_items object (633,24)`; `rec_items object (633,49)`.
- Items: word strings only (no item numbers).
- Recalls: standard; 1,058 repeated positions (on `rec_task == 3` trials the three category-cued recall periods are concatenated in one row; `rec_period` says which); 81 PLI, 568 XLI.
- Times: ms from recall-period onset; they restart for each recall period (437 within-row decreases), max 119,419.
- README: "a handful of subjects have fewer trials than others. This is due to a minor coding error that affected 11 trials from the experiment. We have excluded these trials from the data structure."
- Licence/terms: none.

## KahaEtal10

- Citation (as on the page): Kahana, M. J., Mollison, M. V., and Addis, K. M. (2010). Positional cues in serial learning: The spin list technique. Memory & Cognition, 38 (1), 92-101. ( pdf, data )
- Page link: `https://memory.psych.upenn.edu/files/pubs/KahaEtal10.data.tgz`
- Fetched from: `http://web.archive.org/web/20190616000211id_/http://memory.psych.upenn.edu/files/pubs/KahaEtal10.data.tgz`
- Wayback timestamp: 20190616000211 (2019-06-16 00:02:11 UTC)
- Size: 2319856 bytes; sha256 `7c209b39dc4de6b4e11966f5e94e05299835a8cb1103f671b68e37b4cc2f02d1`
- Task: multi-trial serial learning (spin lists)
- Main format: columnar text (.sl) + raw .par/.gbk

- Task: multi-trial serial learning to criterion (spin lists vs. control lists); not single-trial free recall. Unpacks to `KahaEtal08b.data/` (10,134 members).
- Files: `KahaEtal08b_DataSet_Readme.txt` 6,292 B; `sl/sl/subNNN.sl` (46 subjects; main columnar files); `sl/gbk/subNNN.gbk`; `sl/par/NNN/` raw per-trial `LnnnRmmm.par` (8,171 files) plus `lists.NNN`, `sessions.NNN`, `listlengthorder.NNN`, `startingposition.NNN`, `printme.NNN`; `ffr/sl7FFR-NNN.par` (43 final-free-recall files, "not reported in the paper").
- `.sl` format (README): tab-separated, 9 columns, 64,183 rows in total: "1. subject number 2. serial position condition (0 = control, 1 = spin) 3. list length 4. list number (zero-based) 5. trial number (one-based) 6. serial position input number (-999 denotes an extra-list intrusion) 7. serial position output number 8. word index 9. reaction time". Observed: list lengths 7, 13, 19; column 6 = -999 in 1,841 rows; column 8 = -1 in 404 rows.
- `.par` format (README): "The first line is the list number that the participant has reached during the entire experiment. The columns are as follows: 1. absolute reaction time 2. word index (-1 means intrusion) 3. word spoken, if it was an intrusion".
- Word pool: inside each `.gbk` (`sorted_pool`, alphabetical, zero-based indices) and `lists.NNN` (words in presentation order). Whether the `.sl` word index is 0- or 1-based: unclear (README says zero-based for the gbk response field only).
- Times: `.sl` column 9 and `.par` column 1, ms ("absolute start times").
- README notes: "Subjects 056, 550, 701, and 751 were excluded from the analyses for the paper"; "The first 6 practice trials are not included"; "List length 7 had 7 maximum trials. List length 13 had 13 maximum trials. List length 19 had 16 maximum trials."
- Licence/terms: none.

## PolyEtal09

- Citation (as on the page): Polyn, S. M., Norman, K. A., and Kahana, M. J. (2009a). A context maintenance and retrieval model of organizational processes in free recall. Psychological Review, 116 (1), 129–156. ( pdf, data )
- Page link: `https://memory.psych.upenn.edu/files/pubs/PolyEtal09.data.tgz`
- Fetched from: `http://web.archive.org/web/20190616033640id_/http://memory.psych.upenn.edu/files/pubs/PolyEtal09.data.tgz`
- Wayback timestamp: 20190616033640 (2019-06-16 03:36:40 UTC)
- Size: 4553497 bytes; sha256 `9f7f7e400ebe55ee01cb05f55844960f33d9d499fb59376619854bcd62a8a795`
- Task: free recall with encoding-task manipulation
- Main format: .mat v5 standard struct (3 sub-structs)

- Files (PolyEtal09_PsyRev/): `PolyEtal09_data.mat` 485,131 B; `LSA_tfr.mat` 4,117,950 B (`tfr_wp` object (1297,) lower-case words, the pool; `sem_mat` float64 1297x1297); `README.txt` 4,574 B.
- `data` has three sub-structs: `data.full` (1,394 trials; "all conditions, including practice trials"), `data.co` (631 control trials), `data.sh` (631 task-shift trials). 45 subjects (ids 1..46, 19 missing); 37 with 2 sessions (34 trials in `full`), 8 with 1 session (17).
- `data.full` fields: `subject uint8`, `session uint8` 1/2, `listType uint8` 0/1/2 ("0 = all items studied using the SIZE task, 1 = all items studied using ANIMACY task, 2 = task-shift list"), `pres_itemnos uint16 (T,24)` 1..1297, `react_time int16 (T,24)` (ms to make the task response; min -32129, so some invalid values), `pres_task uint8 (T,24)` 0 = SIZE, 1 = ANIMACY, `listLength` 24, `rec_itemnos int16 (T,26)`, `recalls int16 (T,26)` -2..24, `intrusions int16 (T,26)` -1..16, `times int32 (T,26)`, `task float64 (T,26)` (task of each recalled item; NaN padding; -999 also occurs, presumably at intrusions/repeats: not checked). `data.co`/`data.sh` add `pres_subrec`, `pres_trainno`, `pres_trainlen`, `pres_sertrain`, `train`, `trainlen`, `sertrain` (in `co` the recall-yoked arrays are 24 wide, in `sh` 26).
- Recalls: here repeats ARE coded: `recalls == -2` (479 in `full`), and no positive position repeats within a row. `-1` = intrusion (290 PLI, 348 XLI).
- Which trials of `full` are practice is not flagged: unclear (`full` has 1,394 trials vs 631 + 631 = 1,262).
- Times: "how many milliseconds after the onset of the recall period" (max 89,508).
- Per-item features: encoding task per item, task reaction time.
- Licence/terms: none. README: "Send word if you find anything weird or out of sorts with the data, or the explanation of the organization of the data!"

## PolyEtalTulv

- Citation (as on the page): Polyn, S. M., Norman, K. A., and Kahana, M. J. (2009b). Task context and organization in free recall. Neuropsychologia, 47, 2158-2163. ( pdf, data )
- Page link: `https://memory.psych.upenn.edu/files/pubs/PolyEtalTulv.data.tgz`
- Fetched from: `http://web.archive.org/web/20190616033706id_/http://memory.psych.upenn.edu/files/pubs/PolyEtalTulv.data.tgz`
- Wayback timestamp: 20190616033706 (2019-06-16 03:37:06 UTC)
- Size: 35000 bytes; sha256 `2a4b5d9b14ee3b5d2d8a9def5f15d5b9a8744894b3668bdf3776028d12803c1f`
- Task: free recall with encoding-task manipulation (undocumented file)
- Main format: .mat v5 standard struct (4 sub-structs)

- Files: a single `esw_data.mat` (34,933 B, big-endian MAT v5 written on MAC, 2006). No README, no word pool.
- `data` has sub-structs `full` (288 trials = 24 subjects x 12), `co` (96), `sh` (96), `fake` (96; undocumented). Fields as PolyEtal09: `subject uint8` 1..24, `session` (all 1), `listType` 0/1/2, `pres_itemnos uint8 (T,12)` 1..218, `react_time int16 (T,12)` all -999, `pres_task uint8 (T,12)` 0/1, `rec_itemnos int16 (T,12)`, `recalls int16 (T,12)` -2..12, `intrusions int16 (T,12)` only -1/0, `times uint16 (T,12)`, `task float64 (T,12)`, `resp int16 (T,12)` all -999, `pres_subrec uint8 (T,12)`, `listLength` 12; `co`/`sh`/`fake` add the train fields.
- Recalls: -2 = repetition (31), -1 = intrusion (70, all extra-list with `rec_itemnos` -1; prior-list intrusions are not distinguished). The recall arrays are only 12 wide (= list length).
- Field meanings are inferred from the PolyEtal09 README (same field names); the link between this file and Polyn, Norman & Kahana (2009b) rests on the archive name only. Pool of 218 items is not included: item identities unknown.
- Times: present (max 49,718; units presumably ms, not documented).
- Licence/terms: none.

## GoloEtal08

- Citation (as on the page): Golomb, J. D., Peelle, J. E., Addis, K. M., Kahana, M. J., and Wingfield, A. (2008). Effects of adult aging on utilization of temporal and semantic associations during free and serial recall. Memory & Cognition, 36 (5), 947–956. ( pdf, data )
- Page link: `https://memory.psych.upenn.edu/files/pubs/GoloEtal08.data.tgz`
- Fetched from: `http://web.archive.org/web/20190616033950id_/http://memory.psych.upenn.edu/files/pubs/GoloEtal08.data.tgz`
- Wayback timestamp: 20190616033950 (2019-06-16 03:39:50 UTC)
- Size: 353615 bytes; sha256 `d1174dd1d59db164178883ec7b1b12760a6db31f03dfcf83a6ffa86e270b6869`
- Task: free recall and serial recall, young and older adults
- Main format: columnar text (.sl/.words) per subject

- Files (GoloEtal08/GoloEtal08/): `README.rtf` 1,602 B; `nounpool.txt` (846 lower-case words, alphabetical, 1-based); `young/` and `older/` each with `subNNN.sl`, `subNNN.words`, `sessions.NNN` for 36 subjects (older `sub267.words` is missing, so that subject's presented lists are unavailable).
- Task: free recall and serial recall mixed within subject (condition coded per row), list length 10, 80 lists per subject (README: "Lists 0-39 were completed during the first session; lists 40-79 were from the second session. Lists 0-3 and 40-43 were practice lists.").
- `subNNN.sl`: tab-separated, one row per response, 7 columns (README): "1 subject number 2 recall condition (0=free recall; 1=serial recall) 3 list number 4 input number (serial position in list; -999 is intrusion) 5 output number (order in which words were outputted for this list) 6 word index (noun pool index for outputted word; -1 is word not in pool) 7 reaction time". Young: 15,869 rows, 1,799 intrusions, 356 out-of-pool; older: 14,212 rows, 2,222 intrusions, 375 out-of-pool. Prior-list vs extra-list intrusions are not distinguished (derive from `.words`); repeats not marked.
- `subNNN.words`: one line of 800 pool indices (80 lists x 10, list order). `sessions.NNN`: 80 lines `list <n> 10 1 <rate>` with rate in {800, 1200, 2400} (README: "The only real useful thing from this data file is the presentation rate (column 4) for each list"; the rate is the 5th whitespace token; units presumably ms).
- Lists with no responses have no rows in `.sl`.
- Times: column 7, non-decreasing within a list (cumulative from recall start), max 88,421; units not stated (presumably ms).
- Licence/terms: none.

## HowaEtal07

- Citation (as on the page): Howard, M. W., Venkatadass, V., Norman, K. A., and Kahana, M. J. (2007). Associative processes in immediate recency. Memory & Cognition, 35 (7), 1700–1711. ( pdf, data )
- Page link: `https://memory.psych.upenn.edu/files/pubs/HowaEtal07.data.tgz`
- Fetched from: `http://web.archive.org/web/20190616065334id_/http://memory.psych.upenn.edu/files/pubs/HowaEtal07.data.tgz`
- Wayback timestamp: 20190616065334 (2019-06-16 06:53:34 UTC)
- Size: 742013 bytes; sha256 `d155104c9ee4aedd2cecce193323e9a4cd674fa18f1bd8925b4f80a545461368`
- Task: free recall
- Main format: 5-line text blocks (word strings)

- Files (DAJM-data/): `DAJM.dat` 2,271,215 B; `Readme.txt` 1,443 B.
- Format: text, blocks of 5 tab-separated lines separated by one blank line; 14,017 trials; 293 subjects (277 x 48 trials, 15 x 47, 1 x 16); list length 10; one session.
- Lines (README): 1 "Subject number, Session number, trial number and condition number" (condition 0..4, all five within subject; meaning of the codes is not in the README: unclear); 2 the 10 study words as lower-case strings; 3 "the serial position of the recalled words ... A '-99' denotes an outside intrusion ... any other negative numbers denotes a prior list intrusion ... the first digit following the '-' sign indicates the list lag and the following digit the serial position. For a 4 digit negative number the first 2 digits following the negative number indicates the list lag and the following digits the serial position" (so -108 = 1 list back, position 8; -4703 = 47 lists back, position 3); 4 the recalled words as strings (`-99` for an outside intrusion in 1,280 of the 3,027 cases, otherwise the intruded word); 5 "the reaction time in msec for the each recalled word".
- Every trial has at least one response. Repeats not marked. No word-pool file (words are in the data).
- Times: line 5 decreases within the row in 12,429 of 14,017 trials, so these are inter-response times, not cumulative times (the README does not say which).
- Licence/terms: none.

## ZaroEtal06

- Citation (as on the page): Zaromb, F. M., Howard, M. W., Dolan, E. D., Sirotin, Y. B., Tully, M., Wingfield, A., et al. (2006). Temporal associations and prior-list intrusions in free recall. Journal of Experimental Psychology: Learning, Memory, and Cognition, 32 (4), 792–804. ( pdf, data )
- Page link: `https://memory.psych.upenn.edu/files/pubs/ZaroEtal06.data.tgz`
- Fetched from: `http://web.archive.org/web/20190616175934id_/http://memory.psych.upenn.edu/files/pubs/ZaroEtal06.data.tgz`
- Wayback timestamp: 20190616175934 (2019-06-16 17:59:34 UTC)
- Size: 483317 bytes; sha256 `9b1b47a3f97d7ca391705e9fcac2de0a84ea9d4a1c92bac45bec44f988d5bfae`
- Task: free recall with items repeated across lists
- Main format: 7-line text blocks (item numbers)

- Files: `exp1.dat` 435,313 B; `exp2_young.dat` 249,429; `exp2_older.dat` 154,283; `exp3.dat` 553,569; `README` 1,943 B. No word-pool file (items are numbers only; README: "items range from 1-453").
- Format: text, tab-separated, strict 8-line stride (7 data lines + 1 blank). A trial with no recalls has EMPTY lines 4-7, so do not split on blank lines. Trials: exp1 1,600 (100 subjects x 16), exp2 young 882 (63 x 14), exp2 older 588 (42 x 14), exp3 1,568 (28 subjects x 56 = 4 sessions x 14). List length 20. Subject numbers start at 0.
- Lines (README): 1 "Subject# #Recalls Session# Trial# Condition" (all four files have 5 header columns, although the README says only Exp. 3 has the session column; condition is 1 everywhere); 2 item numbers of the 20 list items (0 occurs 61 times in exp1: unclear; max 481/482 in exp1, 454 in exp2); 3 "Age of list items": "0" not presented before, "X0" presented X lists back and not recalled then, "X1" presented X lists back and recalled; 4 serial position of recalled words 1-20, "-10X" a PLI from X lists back, "-99" an XLI, "-98" an XLI that is a Toronto-noun-pool word; 5 item numbers of recalls ("-1" = XLI); 6 "History" codes (777 = once-presented item, etc.); 7 "Cumulative RTs for recalled items".
- Items repeat across lists by design (line 3), so prior-list status matters for conversion.
- Times: cumulative, presumably ms (max ~180,000 in exp1; one negative value in exp3).
- Licence/terms: none.

## KahaEtal05

- Citation (as on the page): Kahana, M. J., Dolan, E. D., Sauder, C. L., and Wingfield, A. (2005). Intrusions in episodic recall: Age differences in editing of overt responses. Journal of Gerontology: Psychological Sciences, 60 (2), 92–97. ( pdf, data )
- Page link: `https://memory.psych.upenn.edu/files/pubs/KahaEtal05.data.tgz`
- Fetched from: `http://web.archive.org/web/20190616180109id_/http://memory.psych.upenn.edu/files/pubs/KahaEtal05.data.tgz`
- Wayback timestamp: 20190616180109 (2019-06-16 18:01:09 UTC)
- Size: 577926 bytes; sha256 `a339bc21950af2eb041e389527701cfa01928b6574e30eb141136a50589d2aab`
- Task: free recall and externalized free recall, young and older adults
- Main format: raw per-list text files, undocumented

- Files (KahaEtal05/KahaEtal05/): `expt1/README` 165 B, `expt2/README` 198 B, and ~7,900 raw files under `exptN/data/`: per-subject dirs with `S-L.info` and `igor*-distract.S`, `par/S-L.par`, `par/S-L.intru`, `par/S-F.par` (final recall), `par/*.bak`, `par/*.excl`, `lst/igor*-S-L.list`. No struct, no format description, no word pool.
- READMEs in full: expt1 "Small group of younger and older adults in standard free recall with two list lengths (10 and 20 items) to serve as a control to the igor1 experiement. edd 6/28/04"; expt2 "externalized free recall, 1 session, with spacebar instructions comparing young and older adults. 2 list lengths (10 and 20 items)" and "programmed by franklin zaromb and run by emily dolan".
- Observed (not documented): `lst/…-S-L.list` = the list words, one lower-case string per line (10 or 20); `S-L.info` = one line per presented item `time itemcode serialposition`; `S-L.par` = first line an integer equal to the number of word responses in the three files checked (rows with code -5 not counted), then `time<TAB>itemcode` per response (in expt2 the `-5 SPACEBAR` rows are interleaved in the .par as well), item codes 1..149/150 (10 lists per subject: 5 x 10 + 5 x 20 = 150 items, so the code is presumably the item's index in that subject's session; how intrusions appear in `.par`: unclear, no negative codes seen in expt2); `S-L.intru` = `time<TAB>-5<TAB>SPACEBAR` rows (4,964 in expt2: the rejection key-press of externalized recall); distract files = `subject list time a b C|I` arithmetic records.
- Subjects: expt1 24 subject dirs; expt2 80 subject dirs (first digit of the id varies 1..8; which ids are young/older: unclear).
- Times: present in `.par` (presumably ms from recall start).
- Licence/terms: none.

## KahaHowa05

- Citation (as on the page): Kahana, M. J. and Howard, M. W. (2005). Spacing and lag effects in free recall of pure lists. Psychonomic Bulletin & Review, 12 (1), 159–164. ( pdf, data )
- Page link: `https://memory.psych.upenn.edu/files/pubs/KahaHowa05.data.tgz`
- Fetched from: `http://web.archive.org/web/20190616180122id_/http://memory.psych.upenn.edu/files/pubs/KahaHowa05.data.tgz`
- Wayback timestamp: 20190616180122 (2019-06-16 18:01:22 UTC)
- Size: 1921525 bytes; sha256 `3a0a11ceb2f8c6869dd44a382d4b9e755ec06237dc11baba3d350969ac99a21b`
- Task: free recall of lists with repeated (massed/spaced) items
- Main format: 5-line text blocks, no README

- Files: 12 `.dat` text files, no README, no word pool: `sp1.dat` 279,476 B; `sp2L.dat`, `sp2M.dat`, `sp2S.dat`; `sp3L.dat`, `sp3M.dat`, `sp3S.dat`; and `sp2.dat`, `sp2A.dat`, `sp2all.dat`, `sp3.dat`, `sp3all.dat`.
- The clean files use the 5-line block layout of HowaKaha99 (header / presented item numbers / recalled serial positions / recalled item numbers / times), blank-line separated, tab-delimited:
  - `sp1.dat`: 701 trials, 12 subjects (10 x 60 trials), 6 sessions, header = subject, session, trial, condition with condition in {0, 1, 10, 11, 20, 21} (meaning unclear); presentation line has 60 tokens in which each item number appears 3 times (e.g. `471 471 471 229 229 229 ...`), i.e. 20 words x 3 presentations; recalled positions run 1..20 (position = word index, not token index), negatives -99 and -1xx.. codes.
  - `sp2L/M/S.dat`: 295/330/365 trials, 65 subjects, 1 session, header col 4 = 1 (L), 0 (M), 2 (S); 90 presentation tokens (30 words x 3, spaced); positions 1..30.
  - `sp3L/M/S.dat`: 228/254/274 trials, 9 subjects, 6 sessions, same layout.
  - L/M/S presumably = long/medium/short spacing: unclear. Item code 0 appears in presentation lines (36-75 per file): unclear.
- `sp2.dat`, `sp2A.dat`, `sp2all.dat`, `sp3.dat`, `sp3all.dat` are concatenations with 3-column headers, almost no blank-line separators and some non-numeric tokens; relation to the L/M/S files: unclear. Use the L/M/S files.
- Recalls: positive = serial position of the word; -99 = extra-list (item codes 0 and 481 both occur on line 4; presumably these); other negatives = prior-list codes in the -(100 x lag + position) style of HowaKaha99 Exp. 2 (inferred, not documented).
- Times: line 5; contains corrupt values (negative values in sp2 files, 4.29e9 in sp3 files). Cumulative vs inter-response: unclear.
- Licence/terms: none.

## KleiEtal05

- Citation (as on the page): Klein, K. A., Addis, K. M., and Kahana, M. J. (2005). A comparative analysis of serial and free recall. Memory & Cognition, 33 (5), 833–839. ( pdf, data )
- Page link: `https://memory.psych.upenn.edu/files/pubs/KleiEtal05.data.tgz`
- Fetched from: `http://web.archive.org/web/20190616180147id_/http://memory.psych.upenn.edu/files/pubs/KleiEtal05.data.tgz`
- Wayback timestamp: 20190616180147 (2019-06-16 18:01:47 UTC)
- Size: 1942519 bytes; sha256 `b9bab7d4c48c35bda4c146ae3404b25be289ff847406243b7931627732f3431c`
- Task: free recall (2 conditions) and serial recall
- Main format: .mat v5 standard struct + raw .sl

- Files (KleiEtal05/KleiEtal05/): `KleiEtal05.mat` (main, standard struct); `README.txt` 496 B; `subject_data/` raw `subNNN.sl`, `subNNN.gbk`, `subNNN.words` for 18 subjects (000-011, 014, 017, 027, 900-902; `.words` missing for 900-902).
- `data` (3,780 trials = 12 subjects x 315; 105 per condition per subject): `pres_itemnos uint16 (3780,19)` 1..1474; `rec_itemnos int16 (3780,20)`; `times int32 (3780,20)`; `trial uint8` 5..75; `subject uint8` 0..11; `listLength` 19; `recalls int16 (3780,20)` -1..19; `intrusions int16 (3780,20)` -1/0/1 only (prior-list intrusions are all coded 1 regardless of lag: 1,082; extra-list 352); `cond uint8` 0/1/2.
- README: "The .cond field of the .mat file indicates the condition: 0 = FR-V, 1 = FR-C, 2 = SR." and "A few of the subjects were excluded from the analyses in the Klein et al paper (though Krystal Klein never got back to us about which subjects they were.). When converting the raw subject data to the .mat file, I excluded subjects 14,17,27,900,901,902. The first three lists of the first session, as well as the first list in each subsequent session, were practice and were excluded."
- No `session` field; no word pool for the 1..1474 indices in the archive (the `.gbk` files may contain it as in KahaEtal10: not checked).
- Raw `.sl`: 8 tab-separated columns (e.g. `1 0 0 1 19 1 562 1514`); column meanings not documented here (resembles the KahaEtal10 .sl layout): unclear.
- Recalls: standard; 611 unmarked repeats.
- Times: `times`, presumably ms from recall onset (max 120,235; 3 negative values).
- Licence/terms: none.

## KahaEtal02

- Citation (as on the page): Kahana, M. J., Howard, M. W., Zaromb, F., and Wingfield, A. (2002). Age dissociates recency and lag recency effects in free recall. Journal of Experimental Psychology: Learning, Memory, and Cognition, 28 (3), 530–540. ( pdf, data )
- Page link: `https://memory.psych.upenn.edu/files/pubs/KahaEtal02.data.tgz`
- Fetched from: `http://web.archive.org/web/20190617022026id_/http://memory.psych.upenn.edu/files/pubs/KahaEtal02.data.tgz`
- Wayback timestamp: 20190617022026 (2019-06-17 02:20:26 UTC)
- Size: 138789 bytes; sha256 `00874e75a01b34001258fc3d26e592d99ead8e34f285ce41ca399033cc56aeb3`
- Task: immediate and delayed free recall, young and older adults
- Main format: 5-line text blocks (item numbers)

- Files (KahaEtal02/KahaEtal02/): `KahaWingJEP.exp1yng.dat` 119,692 B (1,009 trials, 31 subjects, 33 trials each but one with 19); `KahaWingJEP.exp1old.dat` 103,345 (924 trials, 28 x 33); `KahaWingJEP.exp2yng.dat` 61,545 (575 trials, 25 x 23); `KahaWingJEP.exp2old.dat` 56,710 (558 trials, 25 subjects); `KahaWingJEP.pool` (482 lower-case words); `README` 1,056 B.
- Format: text, 5 tab-separated lines per trial, blocks separated by blank lines; list length 10. README: "Experiment 1: Immediate free recall in young and older adults. Experiment 2: Delayed free recall in young and older adults." Lines: 1 header; 2 "the indices of the words in the list in the Toronto Noun Pool"; 3 "the serial position of each response"; 4 "the index in the Toronto Noun Pool of the response"; 5 "the IRT in ms".
- Header: all four files have 4 columns (subject, session (always 1), trial, condition) although the README gives 3 for Experiment 1; condition = 0 in the young files and 1 in the older files.
- Recalls: "A serial position of -99 means the response was not presented to the subject in that session. A serial position of -n (Experiment 1) means that the response was presented n lists prior. A serial position of -n x 100 -m (Experiment 2) means that the response was presented n lists back, where it occupied serial position m. A noun pool index of 481 is an extra-list intrusion." Observed instead: negatives are of the -(100n + m) form in both experiments (e.g. -104, -3110), and the item code at -99 responses is 0 (out of pool) or a pool index, not 481. Repeats unmarked (same position again).
- Index caveat: in exp1 the recalled item code equals the presented code at that position; in both exp2 files the recalled code is the presented code minus 1 for every correct recall (e.g. presented 222 at position 9, recalled code 221), i.e. lines 2 and 4 of exp2 use different index bases. Which base matches `KahaWingJEP.pool` (482 lines, vs. codes up to 480/481/490): unclear.
- Times: line 5 = inter-response times in ms (not cumulative).
- The HealKaha15 and LohnEtal15 archives contain struct versions of the Exp. 1 data (30 young x 30 trials, 28 older x 30 trials), i.e. with 3 fewer trials per subject than here.
- Licence/terms: none.

## KahaJaco00

- Citation (as on the page): Kahana, M. J. and Jacobs, J. (2000). Inter-response times in serial recall: Effects of intraserial repetition. Journal of Experimental Psychology: Learning, Memory and Cognition, 26, 1188-1197. ( pdf, data )
- Page link: `https://memory.psych.upenn.edu/files/pubs/KahaJaco00.data.tgz`
- Fetched from: `http://web.archive.org/web/20190617053958id_/http://memory.psych.upenn.edu/files/pubs/KahaJaco00.data.tgz`
- Wayback timestamp: 20190617053958 (2019-06-17 05:39:58 UTC)
- Size: 1407164 bytes; sha256 `696424c4bb6241002ffda415096cca726304b5a8be5d58a078ccab7925d1ca3a`
- Task: multi-trial serial learning of letter lists (typed)
- Main format: variable-length text blocks

- Task: multi-trial serial learning of consonant lists with one repeated letter, typed recall; not word free recall.
- Files (KahaJaco00/KahaJaco00/): `kj2000.txt` 4,228,897 B (113,232 lines); `README` 1,201 B.
- Format: text, tab-separated blocks, one block per list. 8,099 lists, 19 subjects, list length 11/12/13 (2,699/2,700/2,700 lists).
- README: "Row 1: 1. Subject # 2. session # 3. List number (within a session) 4. Position of the 1st repeated item w/in the list (the list items are indexed starting at 0). For lists with no repetition, this number is 0 ... 5. Lag between repetitions ( a value of 1 represents massed repetition, 0 means that there is no repeated item) 6. List length 7. Number of times the list was recalled forwards (including the final 3 perfect recalls; excluding the backwards recall test)"; "Row 2: The actual list items, in presentation order. (All characters are represented by their numerical ascii values.)"; "Row 3 -- ??: ... For each recall there are two lines, one with the items actually recalled and another with the reaction times (in milliseconds) ... When the subject presses the spacebar to bypass the entry of an item, a value of -1 is recorded as the recalled item".
- Observed: the recall lines hold 1-based list positions of the typed letters (e.g. `1 2 4 5 3 6 7 5 -1 11 12 -1 13`), not ASCII codes; a repeated letter is reported as the position of its first occurrence. How a letter that was not in the list is coded: unclear. The number of recall-line pairs varies per block (header column 7 plus the backward test).
- Times: per-response reaction times in ms (per keypress, not cumulative).
- Licence/terms: none.

## HowaKaha99

- Citation (as on the page): Howard, M. W. and Kahana, M. J. (1999). Contextual variability and serial position effects in free recall. Journal of Experimental Psychology: Learning, Memory, and Cognition, 25 (4), 923–941. ( pdf, data )
- Page link: `https://memory.psych.upenn.edu/files/pubs/HowaKaha99.data.tgz`
- Fetched from: `http://web.archive.org/web/20190617054037id_/http://memory.psych.upenn.edu/files/pubs/HowaKaha99.data.tgz`
- Wayback timestamp: 20190617054037 (2019-06-17 05:40:37 UTC)
- Size: 174431 bytes; sha256 `8f4851dc28bd712836c1418d1643df0f686e9661092b66bcf7cb53505383574d`
- Task: immediate, delayed and continuous-distractor free recall
- Main format: 5-line text blocks (item numbers)

- Files (HowaKaha99/HowaKaha99/): Exp. 1 `Immed.dat` 83,017 B (701 trials, 62 subjects, 6-18 trials each) and `Delay.dat` 67,738 (664 trials: 660 regular blocks + 4 broken ones; about 62 subjects); Exp. 2 `Ltr0.dat` 82,057 (648 trials), `Ltr1.dat` 56,524 (481), `Ltr2.dat` 78,288 (671), `Ltr3.dat` 60,489 (542), 16 subjects, 10 sessions; `ltr-nounpool.txt` (481 upper-case lines, 1-based; line 481 = `ZZINTRUSION`); `README` 1,428 B.
- Format: text, 5 tab-separated lines per trial, blank line between trials, list length 12. README: line 1 "Subject trial cumulative_trial (Experiment 1) / Subject session trial condition (Experiment 2)"; line 2 "the indices of the words in the list in the Toronto Noun Pool"; line 3 "the serial position of each response"; line 4 "the index in the Toronto Noun Pool of the response"; line 5 "the IRT in ms". "Experiment 2: Ltr0.dat, Ltr1.dat, Ltr2.dat, Ltr3.dat are IPI conditions 0, 2, 8 and 16 s respectively."
- Observed header: 4 columns in all files (subject, session, trial, condition); condition = 0 in Immed, 1 in Delay, 0/1/2/3 in Ltr0..Ltr3.
- Recalls: "-99 means the response was not presented to the subject in that session"; Exp. 1 prior-list intrusions appear as -100, -200, ... (= -100 x lists back, no position), not "-n" as the README says; Exp. 2 as -(100 x n + m). Item index 481 = intrusion (used for -99 and for Exp. 1 PLIs; in Exp. 2 about half of the -99 responses carry a real pool index). Repeats unmarked.
- `Delay.dat` has 4 trials with a stray blank line between line 3 and line 4 (subjects 148, 132, 129, 600), which breaks naive blank-line splitting.
- Times: line 5 = inter-response times in ms (not cumulative).
- README: "For further information, analysis code, contact Marc Howard."
- Licence/terms: none.

## MurdKaha93b

- Citation (as on the page): Murdock, B. B. and Kahana, M. J. (1993). List-strength and list-length effects: Reply to Shiffrin, Ratcliff, Murnane, and Nobel. Journal of Experimental Psychology: Learning, Memory and Cognition, 19 (6), 1450-1453. ( pdf, data )
- Page link: `https://memory.psych.upenn.edu/files/pubs/MurdKaha93b.data.tgz`
- Fetched from: `http://web.archive.org/web/20190617054221id_/http://memory.psych.upenn.edu/files/pubs/MurdKaha93b.data.tgz`
- Wayback timestamp: 20190617054221 (2019-06-17 05:42:21 UTC)
- Size: 203010 bytes; sha256 `f075c3614911bdce09a12f8487e82e24ebc04e5a0a54160a1f9f0e6428461406`
- Task: recognition with confidence judgments (OUT OF SCOPE after inspection)
- Main format: fixed-width text (recognition)

- OUT OF SCOPE after inspection: the archive holds recognition data, not recall. README: "RCMT16. These are data reported on in both Murdock & Anderson (1975) and Murdock & Kahana (1993b). Recognition memory with confidence judgments." Files: `rcmt16.txt` 720,000 B (3,200 lines of fixed-width 6-digit cells: 1 digit key, 2 digits lag (255 = new item), 3 digits latency in 10 ms units; "5 subjects x 20 sessions per subject"), `README` 1,041 B. Not catalogued further.

## Not fetched

14 in-scope datasets had no Wayback capture and the live host was down: DougEtal23, CoheKaha22, KateEtal22, FarrEtal13, Farr08, HowaEtal08, Farr06, RomnEtal93, MurdMetc78, Robe72, Madi71, MurdOkad70, MurdWalk69, Murd62. See `not_fetched.md`.

## Out of scope (not downloaded)

ParoEtal26 (order reconstruction), HerwEtal23 (intracranial/spatial), MannEtal14a (wayfinding), PantEtal08 (face-name associations), FarrMcLa07 (recognition), NewmEtal07 (navigation), SchwEtal05 (recognition), Kaha02 (paired associates), KahaCapl02 (probed recall), KahaSeku02 (visual), KahaBenn94 (visual). `.code.tgz`/`.model.tgz`/`.stimuli.tgz` links were not datasets; only `LohnEtal15.model.tgz` was fetched, for its README.
