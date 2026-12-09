"""Where each Penn archive came from: citation as on the Penn "Data Archive" page (as
recorded in notes/penn/catalog.json), the Wayback Machine URL it was fetched from, the
Wayback timestamp and the sha256 of the .tgz file.

Five citations differ from the page, after a check against the Crossref and PubMed records
of the papers: PolyEtal11 (title "scale insensitivity", journal name), ZaroEtal06 (seventh
author instead of "et al."), PolyEtalTulv (issue number), MillEtal12a (initials "E. M.",
journal name) and LohnKaha14b (journal name)."""

ARCHIVES = {'PEERS': {'citation': 'The entirety of the PEERS 1-3 behavioral dataset is available here.',
           'source_url': 'http://web.archive.org/web/20221017032043id_/https://memory.psych.upenn.edu/files/PEERS.data.tgz',
           'wayback_timestamp': '20221017032043',
           'sha256': '45a25dc3a76d1f2fcfcc819999b7ba071f355a1f313468d4e4176099a35765d3'},
 'HealKaha15': {'citation': 'Healey, M. K. and Kahana, M. J. (2016). A four-component model of age-related '
                            'memory change. Psychological Review, 123 (1), 23–69. ( pdf, supplemental, data, '
                            'code )',
                'source_url': 'http://web.archive.org/web/20240727123237id_/https://memory.psych.upenn.edu/files/pubs/HealKaha15.data.tgz',
                'wayback_timestamp': '20240727123237',
                'sha256': '8d02cdac3fcf0c5c06e0a8670df90ee8a7349eb2b7975ef8d6647a30f25c5501'},
 'LohnEtal15': {'citation': 'Lohnas, L. J., Polyn, S. M., and Kahana, M. J. (2015). Expanding the scope of '
                            'memory search: Modeling intralist and interlist effects in free recall. '
                            'Psychological Review, 122 (2), 337–363. ( pdf, data, model, errata )',
                'source_url': 'http://web.archive.org/web/20190615233225id_/http://memory.psych.upenn.edu/files/pubs/LohnEtal15.data.tgz',
                'wayback_timestamp': '20190615233225',
                'sha256': '9efc8790c54a876533f6eac717bfad209c3b1553114e29435edabb43abb1715a'},
 'HealEtal14': {'citation': 'Healey, M. K., Crutchley, P., and Kahana, M. J. (2014). Individual differences '
                            'in memory search and their relation to intelligence. Journal of Experimental '
                            'Psychology: General, 143 (4), 1553–1569. ( pdf, data )',
                'source_url': 'http://web.archive.org/web/20240422204540id_/https://memory.psych.upenn.edu/files/pubs/HealEtal14.data.tgz',
                'wayback_timestamp': '20240422204540',
                'sha256': '409f7435f1a177682351f2031c95d3d57a3227cb19ec884509e0a6ba526644fc'},
 'HealKaha14': {'citation': 'Healey, M. K. and Kahana, M. J. (2014). Is memory search governed by universal '
                            'principles or idiosyncratic strategies? Journal of Experimental Psychology: '
                            'General, 143 (2), 575–596. ( pdf, data )',
                'source_url': 'http://web.archive.org/web/20240727121923id_/https://memory.psych.upenn.edu/files/pubs/HealKaha14.data.tgz',
                'wayback_timestamp': '20240727121923',
                'sha256': 'f6239bea3c5b08001fbbee89673de0c6f0a98b8dd232819fdb401665a602b206'},
 'LohnKaha14b': {'citation': 'Lohnas, L. J. and Kahana, M. J. (2014). Compound cuing in free recall. Journal '
                             'of Experimental Psychology: Learning, Memory, and Cognition, 40 (1), 12–24. ( '
                             'pdf, data )',
                 'source_url': 'http://web.archive.org/web/20190615234021id_/http://memory.psych.upenn.edu/files/pubs/LohnKaha12a.data.tgz',
                 'wayback_timestamp': '20190615234021',
                 'sha256': '288f68757972f51509acc5f4d3ef3ff25fb6b64b12beb0b0fc1ddcf7b8d0cebf'},
 'MillEtal12a': {'citation': 'Miller, J. F., Lazarus, E. M., Polyn, S. M., and Kahana, M. J. (2013). Spatial '
                             'clustering during memory search. Journal of Experimental Psychology: Learning, '
                             'Memory, and Cognition, 39 (3), 773–781. ( pdf, data )',
                 'source_url': 'http://web.archive.org/web/20190615235201id_/http://memory.psych.upenn.edu/files/pubs/MillEtal12a.data.tgz',
                 'wayback_timestamp': '20190615235201',
                 'sha256': 'cfb1e69eb9f40e278f688aa8918e9e43a4d4e1139b272f819d9edb0b300102e9'},
 'PolyEtal11': {'citation': 'Polyn, S. M., Erlikhman, G., and Kahana, M. J. (2011). Semantic cuing and the '
                            'scale insensitivity of recency and contiguity. Journal of Experimental Psychology: '
                            'Learning, Memory, and Cognition, 37 (3), 766-775. ( pdf, data )',
                'source_url': 'http://web.archive.org/web/20190616000051id_/http://memory.psych.upenn.edu/files/pubs/PolyEtal11.data.tgz',
                'wayback_timestamp': '20190616000051',
                'sha256': 'f60a2cc2dd15d759824edb199ebb725f694ae34ffb37d735b216b5567c233d56'},
 'KahaEtal10': {'citation': 'Kahana, M. J., Mollison, M. V., and Addis, K. M. (2010). Positional cues in '
                            'serial learning: The spin list technique. Memory & Cognition, 38 (1), 92-101. ( '
                            'pdf, data )',
                'source_url': 'http://web.archive.org/web/20190616000211id_/http://memory.psych.upenn.edu/files/pubs/KahaEtal10.data.tgz',
                'wayback_timestamp': '20190616000211',
                'sha256': '7c209b39dc4de6b4e11966f5e94e05299835a8cb1103f671b68e37b4cc2f02d1'},
 'PolyEtal09': {'citation': 'Polyn, S. M., Norman, K. A., and Kahana, M. J. (2009a). A context maintenance '
                            'and retrieval model of organizational processes in free recall. Psychological '
                            'Review, 116 (1), 129–156. ( pdf, data )',
                'source_url': 'http://web.archive.org/web/20190616033640id_/http://memory.psych.upenn.edu/files/pubs/PolyEtal09.data.tgz',
                'wayback_timestamp': '20190616033640',
                'sha256': '9f7f7e400ebe55ee01cb05f55844960f33d9d499fb59376619854bcd62a8a795'},
 'PolyEtalTulv': {'citation': 'Polyn, S. M., Norman, K. A., and Kahana, M. J. (2009b). Task context and '
                              'organization in free recall. Neuropsychologia, 47 (11), 2158-2163. ( pdf, data )',
                  'source_url': 'http://web.archive.org/web/20190616033706id_/http://memory.psych.upenn.edu/files/pubs/PolyEtalTulv.data.tgz',
                  'wayback_timestamp': '20190616033706',
                  'sha256': '2a4b5d9b14ee3b5d2d8a9def5f15d5b9a8744894b3668bdf3776028d12803c1f'},
 'GoloEtal08': {'citation': 'Golomb, J. D., Peelle, J. E., Addis, K. M., Kahana, M. J., and Wingfield, A. '
                            '(2008). Effects of adult aging on utilization of temporal and semantic '
                            'associations during free and serial recall. Memory & Cognition, 36 (5), '
                            '947–956. ( pdf, data )',
                'source_url': 'http://web.archive.org/web/20190616033950id_/http://memory.psych.upenn.edu/files/pubs/GoloEtal08.data.tgz',
                'wayback_timestamp': '20190616033950',
                'sha256': 'd1174dd1d59db164178883ec7b1b12760a6db31f03dfcf83a6ffa86e270b6869'},
 'HowaEtal07': {'citation': 'Howard, M. W., Venkatadass, V., Norman, K. A., and Kahana, M. J. (2007). '
                            'Associative processes in immediate recency. Memory & Cognition, 35 (7), '
                            '1700–1711. ( pdf, data )',
                'source_url': 'http://web.archive.org/web/20190616065334id_/http://memory.psych.upenn.edu/files/pubs/HowaEtal07.data.tgz',
                'wayback_timestamp': '20190616065334',
                'sha256': 'd155104c9ee4aedd2cecce193323e9a4cd674fa18f1bd8925b4f80a545461368'},
 'ZaroEtal06': {'citation': 'Zaromb, F. M., Howard, M. W., Dolan, E. D., Sirotin, Y. B., Tully, M., '
                            'Wingfield, A., and Kahana, M. J. (2006). Temporal associations and prior-list intrusions '
                            'in free recall. Journal of Experimental Psychology: Learning, Memory, and '
                            'Cognition, 32 (4), 792–804. ( pdf, data )',
                'source_url': 'http://web.archive.org/web/20190616175934id_/http://memory.psych.upenn.edu/files/pubs/ZaroEtal06.data.tgz',
                'wayback_timestamp': '20190616175934',
                'sha256': '9b1b47a3f97d7ca391705e9fcac2de0a84ea9d4a1c92bac45bec44f988d5bfae'},
 'KahaEtal05': {'citation': 'Kahana, M. J., Dolan, E. D., Sauder, C. L., and Wingfield, A. (2005). '
                            'Intrusions in episodic recall: Age differences in editing of overt responses. '
                            'Journal of Gerontology: Psychological Sciences, 60 (2), 92–97. ( pdf, data )',
                'source_url': 'http://web.archive.org/web/20190616180109id_/http://memory.psych.upenn.edu/files/pubs/KahaEtal05.data.tgz',
                'wayback_timestamp': '20190616180109',
                'sha256': 'a339bc21950af2eb041e389527701cfa01928b6574e30eb141136a50589d2aab'},
 'KahaHowa05': {'citation': 'Kahana, M. J. and Howard, M. W. (2005). Spacing and lag effects in free recall '
                            'of pure lists. Psychonomic Bulletin & Review, 12 (1), 159–164. ( pdf, data )',
                'source_url': 'http://web.archive.org/web/20190616180122id_/http://memory.psych.upenn.edu/files/pubs/KahaHowa05.data.tgz',
                'wayback_timestamp': '20190616180122',
                'sha256': '3a0a11ceb2f8c6869dd44a382d4b9e755ec06237dc11baba3d350969ac99a21b'},
 'KleiEtal05': {'citation': 'Klein, K. A., Addis, K. M., and Kahana, M. J. (2005). A comparative analysis of '
                            'serial and free recall. Memory & Cognition, 33 (5), 833–839. ( pdf, data )',
                'source_url': 'http://web.archive.org/web/20190616180147id_/http://memory.psych.upenn.edu/files/pubs/KleiEtal05.data.tgz',
                'wayback_timestamp': '20190616180147',
                'sha256': 'b9bab7d4c48c35bda4c146ae3404b25be289ff847406243b7931627732f3431c'},
 'KahaEtal02': {'citation': 'Kahana, M. J., Howard, M. W., Zaromb, F., and Wingfield, A. (2002). Age '
                            'dissociates recency and lag recency effects in free recall. Journal of '
                            'Experimental Psychology: Learning, Memory, and Cognition, 28 (3), 530–540. ( '
                            'pdf, data )',
                'source_url': 'http://web.archive.org/web/20190617022026id_/http://memory.psych.upenn.edu/files/pubs/KahaEtal02.data.tgz',
                'wayback_timestamp': '20190617022026',
                'sha256': '00874e75a01b34001258fc3d26e592d99ead8e34f285ce41ca399033cc56aeb3'},
 'KahaJaco00': {'citation': 'Kahana, M. J. and Jacobs, J. (2000). Inter-response times in serial recall: '
                            'Effects of intraserial repetition. Journal of Experimental Psychology: '
                            'Learning, Memory and Cognition, 26, 1188-1197. ( pdf, data )',
                'source_url': 'http://web.archive.org/web/20190617053958id_/http://memory.psych.upenn.edu/files/pubs/KahaJaco00.data.tgz',
                'wayback_timestamp': '20190617053958',
                'sha256': '696424c4bb6241002ffda415096cca726304b5a8be5d58a078ccab7925d1ca3a'},
 'HowaKaha99': {'citation': 'Howard, M. W. and Kahana, M. J. (1999). Contextual variability and serial '
                            'position effects in free recall. Journal of Experimental Psychology: Learning, '
                            'Memory, and Cognition, 25 (4), 923–941. ( pdf, data )',
                'source_url': 'http://web.archive.org/web/20190617054037id_/http://memory.psych.upenn.edu/files/pubs/HowaKaha99.data.tgz',
                'wayback_timestamp': '20190617054037',
                'sha256': '8f4851dc28bd712836c1418d1643df0f686e9661092b66bcf7cb53505383574d'},
 'MurdKaha93b': {'citation': 'Murdock, B. B. and Kahana, M. J. (1993). List-strength and list-length '
                             'effects: Reply to Shiffrin, Ratcliff, Murnane, and Nobel. Journal of '
                             'Experimental Psychology: Learning, Memory and Cognition, 19 (6), 1450-1453. ( '
                             'pdf, data )',
                 'source_url': 'http://web.archive.org/web/20190617054221id_/http://memory.psych.upenn.edu/files/pubs/MurdKaha93b.data.tgz',
                 'wayback_timestamp': '20190617054221',
                 'sha256': 'f075c3614911bdce09a12f8487e82e24ebc04e5a0a54160a1f9f0e6428461406'}}
