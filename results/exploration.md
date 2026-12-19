# Exploration des données

954 participants, 334 COVID+ (35.0%).


## covid_status

| covid_status                |   test |   train |   total |
|:----------------------------|-------:|--------:|--------:|
| healthy                     |     87 |     335 |     422 |
| no_resp_illness_exposed     |     19 |      83 |     102 |
| positive_asymp              |      5 |      35 |      40 |
| positive_mild               |     49 |     176 |     225 |
| positive_moderate           |     13 |      56 |      69 |
| recovered_full              |     13 |      56 |      69 |
| resp_illness_not_identified |      5 |      22 |      27 |
| total                       |    191 |     763 |     954 |

## g

| g      |   test |   train |   total |
|:-------|-------:|--------:|--------:|
| female |     68 |     238 |     306 |
| male   |    123 |     524 |     647 |
| other  |      0 |       1 |       1 |
| total  |    191 |     763 |     954 |

## age_bin

| age_bin   |   test |   train |   total |
|:----------|-------:|--------:|--------:|
| (0, 30]   |     83 |     335 |     418 |
| (30, 45]  |     50 |     256 |     306 |
| (45, 60]  |     42 |     126 |     168 |
| (60, 120] |     16 |      46 |      62 |
| total     |    191 |     763 |     954 |

## period

| period   |   test |   train |   total |
|:---------|-------:|--------:|--------:|
| 2020     |     80 |     335 |     415 |
| 2021     |    111 |     428 |     539 |
| total    |    191 |     763 |     954 |

## Part de COVID+ par période (confusion possible)

|   period |   COVID− |   COVID+ |
|---------:|---------:|---------:|
|     2020 |    0.759 |    0.241 |
|     2021 |    0.566 |    0.434 |

## Âge (années)

|   covid |   count |   mean |   std |   min |   25% |   50% |   75% |   max |
|--------:|--------:|-------:|------:|------:|------:|------:|------:|------:|
|       0 |     620 |   34.3 |  12.4 |     2 |    25 |    31 |  42   |    87 |
|       1 |     334 |   39.7 |  16.2 |     1 |    26 |    36 |  51.8 |    86 |

## Enregistrements retenus après prétraitement

| modality          |   ok |   pas d'épisode détecté |
|:------------------|-----:|------------------------:|
| breathing-deep    |  780 |                       6 |
| breathing-shallow |  734 |                      12 |
| cough-heavy       |  889 |                       8 |
| cough-shallow     |  882 |                      19 |

| modality          |   dur_clean |   n_seg |
|:------------------|------------:|--------:|
| breathing-deep    |        9.3  |       7 |
| breathing-shallow |        6.46 |       4 |
| cough-heavy       |        1.84 |       4 |
| cough-shallow     |        1.6  |       3 |