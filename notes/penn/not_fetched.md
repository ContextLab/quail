# In-scope datasets that could not be fetched

Checked 2026-12-08. The live host was probed once at the start (`https://memory.psych.upenn.edu/files/pubs/Murd62.data.tgz`, curl exit 28, connection timed out after 15 s) and, as instructed, not tried again for the other files. For each file the Wayback CDX API was queried for the https:// and http:// forms (`http://web.archive.org/cdx/search/cdx?url=<url>&output=json&filter=statuscode:200&limit=-3`); a prefix query over `memory.psych.upenn.edu/files/` (all status codes, saved as `cdx_all.txt`) and `cdx_pubs.txt` were also searched for alternate names; none were found for these files. No other mirror was tried.

## DougEtal23

- Citation (as on the page): Dougherty, M. R., Halpern, D. J., and Kahana, M. J. (2023). Forward and backward recall dynamics. Journal of Experimental Psychology: Learning, Memory, and Cognition, 49 (11), 1752-1772. ( pdf, supplemental, data, poster, code )
- Expected content: forward and backward serial recall (per title; not inspected)
- Attempts:
  - `https://memory.psych.upenn.edu/files/pubs/DougEtal23.data.tgz` -> live host connection timed out (15 s) on the first probe at session start; live attempts skipped thereafter as instructed
  - `CDX https://memory.psych.upenn.edu/files/pubs/DougEtal23.data.tgz` -> 0 captures with status 200
  - `CDX http://memory.psych.upenn.edu/files/pubs/DougEtal23.data.tgz` -> 0 captures with status 200

## CoheKaha22

- Citation (as on the page): Cohen, R. T. and Kahana, M. J. (2022). A memory based theory of emotional disorders. Psychological Review, 129 (4), 742-776. ( pdf, data )
- Expected content: free recall / model paper (content unknown; not inspected)
- Attempts:
  - `https://memory.psych.upenn.edu/files/pubs/CoheKaha22.data.tgz` -> live host connection timed out (15 s) on the first probe at session start; live attempts skipped thereafter as instructed
  - `CDX https://memory.psych.upenn.edu/files/pubs/CoheKaha22.data.tgz` -> 0 captures with status 200
  - `CDX http://memory.psych.upenn.edu/files/pubs/CoheKaha22.data.tgz` -> 0 captures with status 200

## KateEtal22

- Citation (as on the page): Katerman, B. S., Li, Y., Pazdera, J. K., Keane, C., and Kahana, M. J. (2022). EEG biomarkers of free recall. NeuroImage, 246, 118748. ( pdf, data, code )
- Expected content: free recall with EEG (content unknown; not inspected)
- Attempts:
  - `https://memory.psych.upenn.edu/files/pubs/KateEtal22.data.tgz` -> live host connection timed out (15 s) on the first probe at session start; live attempts skipped thereafter as instructed
  - `CDX https://memory.psych.upenn.edu/files/pubs/KateEtal22.data.tgz` -> 0 captures with status 200
  - `CDX http://memory.psych.upenn.edu/files/pubs/KateEtal22.data.tgz` -> 0 captures with status 200

## FarrEtal13

- Citation (as on the page): Farrell, S., Hurlstone, M. J., and Lewandowsky, S. (2013). Sequential dependencies in recall of sequences: Filling in the blanks. Memory & Cognition, 41, 938-952. ( data )
- Expected content: serial recall (per title; not inspected)
- Attempts:
  - `https://memory.psych.upenn.edu/files/pubs/FarrEtal13.data.tgz` -> live host connection timed out (15 s) on the first probe at session start; live attempts skipped thereafter as instructed
  - `CDX https://memory.psych.upenn.edu/files/pubs/FarrEtal13.data.tgz` -> 0 captures with status 200
  - `CDX http://memory.psych.upenn.edu/files/pubs/FarrEtal13.data.tgz` -> 0 captures with status 200

## Farr08

- Citation (as on the page): Farrell, S. (2008). Multiple roles for time in short-term memory: Evidence from serial recall of order and timing. Journal of Experimental Psychology: Learning, Memory, & Cognition, 34, 128–145. ( data )
- Expected content: serial recall of order and timing (per title; not inspected)
- Attempts:
  - `https://memory.psych.upenn.edu/files/pubs/Farr08.data.tgz` -> live host connection timed out (15 s) on the first probe at session start; live attempts skipped thereafter as instructed
  - `CDX https://memory.psych.upenn.edu/files/pubs/Farr08.data.tgz` -> 0 captures with status 200
  - `CDX http://memory.psych.upenn.edu/files/pubs/Farr08.data.tgz` -> 0 captures with status 200

## HowaEtal08

- Citation (as on the page): Howard, M. W., Youker, T. E., and Venkatadass, V. (2008). The persistence of memory: Contiguity effects across hundreds of seconds. Psychonomic Bulletin & Review, 15, 58–63. ( data )
- Expected content: free recall (per title; not inspected)
- Attempts:
  - `https://memory.psych.upenn.edu/files/pubs/HowaEtal08.data.tgz` -> live host connection timed out (15 s) on the first probe at session start; live attempts skipped thereafter as instructed
  - `CDX https://memory.psych.upenn.edu/files/pubs/HowaEtal08.data.tgz` -> 0 captures with status 200
  - `CDX http://memory.psych.upenn.edu/files/pubs/HowaEtal08.data.tgz` -> 0 captures with status 200

## Farr06

- Citation (as on the page): Farrell, S. (2006). Mixed-list phonological similarity effects in delayed serial recall. Journal of Memory and Language, 55 (4), 587-600. ( data )
- Expected content: serial recall (per title; not inspected)
- Attempts:
  - `https://memory.psych.upenn.edu/files/pubs/Farr06.data.tgz` -> live host connection timed out (15 s) on the first probe at session start; live attempts skipped thereafter as instructed
  - `CDX https://memory.psych.upenn.edu/files/pubs/Farr06.data.tgz` -> 0 captures with status 200
  - `CDX http://memory.psych.upenn.edu/files/pubs/Farr06.data.tgz` -> 0 captures with status 200

## RomnEtal93

- Citation (as on the page): Romney, A. K., Brewer, D. D., and Batchelder, W. H. (1993). Predicting clustering from semantic structure. Psychological Science, 4, 28-34. ( data )
- Expected content: free recall, clustering (per title; not inspected)
- Attempts:
  - `https://memory.psych.upenn.edu/files/pubs/RomnEtal93.data.tgz` -> live host connection timed out (15 s) on the first probe at session start; live attempts skipped thereafter as instructed
  - `CDX https://memory.psych.upenn.edu/files/pubs/RomnEtal93.data.tgz` -> 0 captures with status 200
  - `CDX http://memory.psych.upenn.edu/files/pubs/RomnEtal93.data.tgz` -> 0 captures with status 200

## MurdMetc78

- Citation (as on the page): Murdock, B. B. and Metcalfe, J. (1978). Controlled rehearsal in single-trial free recall. Journal of Verbal Learning and Verbal Behavior, 17 (3), 309-324. ( data )
- Expected content: free recall (per title; not inspected)
- Attempts:
  - `https://memory.psych.upenn.edu/files/pubs/MurdMetc78.data.tgz` -> live host connection timed out (15 s) on the first probe at session start; live attempts skipped thereafter as instructed
  - `CDX https://memory.psych.upenn.edu/files/pubs/MurdMetc78.data.tgz` -> 0 captures with status 200
  - `CDX http://memory.psych.upenn.edu/files/pubs/MurdMetc78.data.tgz` -> 0 captures with status 200

## Robe72

- Citation (as on the page): Roberts, W. A. (1972). Free recall of word lists varying in length and rate of presentation: A test of total-time hypotheses. Journal of Experimental Psychology, 92 (3), 365-372. ( data )
- Expected content: free recall (per title; not inspected)
- Attempts:
  - `https://memory.psych.upenn.edu/files/pubs/Robe72.data.tgz` -> live host connection timed out (15 s) on the first probe at session start; live attempts skipped thereafter as instructed
  - `CDX https://memory.psych.upenn.edu/files/pubs/Robe72.data.tgz` -> 0 captures with status 200
  - `CDX http://memory.psych.upenn.edu/files/pubs/Robe72.data.tgz` -> 0 captures with status 200

## Madi71

- Citation (as on the page): Madigan, S. A. (1971). Modality and recall order interactions in short-term memory for serial order. Journal of Experimental Psychology, 87 (2), 294-296. ( data )
- Expected content: serial-order recall (per title; not inspected)
- Attempts:
  - `https://memory.psych.upenn.edu/files/pubs/Madi71.data.tgz` -> live host connection timed out (15 s) on the first probe at session start; live attempts skipped thereafter as instructed
  - `CDX https://memory.psych.upenn.edu/files/pubs/Madi71.data.tgz` -> 0 captures with status 200
  - `CDX http://memory.psych.upenn.edu/files/pubs/Madi71.data.tgz` -> 0 captures with status 200

## MurdOkad70

- Citation (as on the page): Murdock, B. B. and Okada, R. (1970). Interresponse times in single- trial free recall. Journal of Verbal Learning and Verbal Behavior, 86 (2), 263–267. ( data )
- Expected content: free recall with inter-response times (per title; not inspected)
- Attempts:
  - `https://memory.psych.upenn.edu/files/pubs/MurdOkad70.data.tgz` -> live host connection timed out (15 s) on the first probe at session start; live attempts skipped thereafter as instructed
  - `CDX https://memory.psych.upenn.edu/files/pubs/MurdOkad70.data.tgz` -> 0 captures with status 200
  - `CDX http://memory.psych.upenn.edu/files/pubs/MurdOkad70.data.tgz` -> 0 captures with status 200

## MurdWalk69

- Citation (as on the page): Murdock, B. B. and Walker, K. D. (1969). Modality effects in free recall. Journal of Verbal Learning and Verbal Behavior, 8 (5), 665-676. ( data )
- Expected content: free recall (per title; not inspected)
- Attempts:
  - `https://memory.psych.upenn.edu/files/pubs/MurdWalk69.data.tgz` -> live host connection timed out (15 s) on the first probe at session start; live attempts skipped thereafter as instructed
  - `CDX https://memory.psych.upenn.edu/files/pubs/MurdWalk69.data.tgz` -> 0 captures with status 200
  - `CDX http://memory.psych.upenn.edu/files/pubs/MurdWalk69.data.tgz` -> 0 captures with status 200

## Murd62

- Citation (as on the page): Murdock, B. B. (1962). The serial position effect of free recall. Journal of Experimental Psychology, 64 (5), 482-488. ( data )
- Expected content: free recall (per title; not inspected)
- Attempts:
  - `https://memory.psych.upenn.edu/files/pubs/Murd62.data.tgz` -> live host: curl (28) connection timed out after 15 s
  - `CDX https://memory.psych.upenn.edu/files/pubs/Murd62.data.tgz` -> 0 captures with status 200
  - `CDX http://memory.psych.upenn.edu/files/pubs/Murd62.data.tgz` -> 0 captures with status 200

## Fetched only under an alternate name

- LohnKaha14b (Lohnas & Kahana 2014): the page link `/files/pubs/LohnKaha14b.data.tgz` has no capture; `LohnKaha14.data.tgz` has none either; `LohnKaha12a.data.tgz` (listed in `cdx_pubs.txt`) was fetched instead. Attempts:
  - `https://memory.psych.upenn.edu/files/pubs/LohnKaha14b.data.tgz` -> live host connection timed out (15 s) on the first probe at session start; live attempts skipped thereafter as instructed
  - `CDX https://memory.psych.upenn.edu/files/pubs/LohnKaha14b.data.tgz` -> 0 captures with status 200
  - `CDX http://memory.psych.upenn.edu/files/pubs/LohnKaha14b.data.tgz` -> 0 captures with status 200
  - `CDX https://memory.psych.upenn.edu/files/pubs/LohnKaha14.data.tgz` -> 0 captures with status 200
  - `CDX http://memory.psych.upenn.edu/files/pubs/LohnKaha14.data.tgz` -> 0 captures with status 200
  - `CDX https://memory.psych.upenn.edu/files/pubs/LohnKaha12a.data.tgz` -> 2 captures with status 200
  - `CDX http://memory.psych.upenn.edu/files/pubs/LohnKaha12a.data.tgz` -> 2 captures with status 200
  - `http://web.archive.org/web/20190615234021id_/http://memory.psych.upenn.edu/files/pubs/LohnKaha12a.data.tgz` -> rc=0 200 401062 

## Fetched but out of scope

- MurdKaha93b: the archive is recognition-memory data (RCMT16), not recall.
