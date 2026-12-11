## Table II: utterances per speaker

| Speaker | Severity | Train | Valid | Test | Total |
|---|---|---|---|---|---|
| F01 | severe | 91 | 11 | 12 | 114 |
| F03 | moderate | 0 | 0 | 540 | 540 |
| F04 | mild | 338 | 42 | 43 | 423 |
| M01 | severe | 295 | 37 | 37 | 369 |
| M02 | severe | 308 | 38 | 39 | 385 |
| M03 | mild | 0 | 0 | 401 | 401 |
| M04 | severe | 0 | 0 | 378 | 378 |
| M05 | moderate-severe | 370 | 46 | 46 | 462 |
| **Total** | | 1402 | 174 | 1496 | 3072 |

Hours: train 1.44 h, valid 0.19 h, test 1.33 h, total 2.96 h

## Table IV: training runs (selection = lowest validation loss)

| Run | Mode | Peak lr | Best epoch | Epochs run | Best valid loss | Train h | Peak GPU MB |
|---|---|---|---|---|---|---|---|
| adapter | adapter | 0.001 | 27 | 30 | 6.3279 | 0.090 | 1769.2 |
| adapter_lr3e-3 | adapter | 0.003 | 29 | 30 | 5.0197 | 0.094 | 1769.2 |
| adapter_lr5e-3 | adapter | 0.005 | 29 | 30 | 5.1898 | 0.107 | 1769.2 |
| adapter_r128 | adapter | 0.001 | 29 | 30 | 5.4703 | 0.090 | 1783.4 |
| adapter_r128_lr3e-3 | adapter | 0.003 | 29 | 30 | 4.4380 | 0.103 | 1783.4 |
| adapter_r128_lr3e-3_ep60 | adapter | 0.003 | 24 | 30 | 5.0907 | 0.100 | 1783.4 |
| adapter_r128_lr5e-3 | adapter | 0.005 | 29 | 30 | 4.7366 | 0.111 | 1783.4 |
| adapter_r16 | adapter | 0.001 | 23 | 29 | 7.8111 | 0.086 | 1758.5 |
| adapter_r256_lr3e-3_ep60 | adapter | 0.003 | 59 | 60 | 3.6700 | 0.184 | 1814.8 |
| adapter_r256_lr3e-3_ep60_s1 | adapter | 0.003 | 40 | 46 | 3.9406 | 0.144 | 1811.9 |
| adapter_r256_lr3e-3_ep60_s2 | adapter | 0.003 | 25 | 31 | 4.4647 | 0.100 | 1825.2 |
| adapter_r32 | adapter | 0.001 | 28 | 30 | 7.1225 | 0.098 | 1762.1 |
| adapter_upper | adapter | 0.001 | 28 | 30 | 8.4371 | 0.078 | 1107.7 |
| finetune | finetune | 2e-05 | 29 | 30 | 7.7651 | 0.109 | 2668.0 |
| finetune_ep60 | finetune | 2e-05 | 59 | 60 | 6.1849 | 0.233 | 2668.0 |
| finetune_lr1e-4 | finetune | 0.0001 | 28 | 30 | 4.3859 | 0.113 | 2668.0 |
| finetune_lr1e-4_ep60 | finetune | 0.0001 | 37 | 43 | 3.7318 | 0.162 | 2668.0 |
| finetune_lr2e-4_ep60 | finetune | 0.0002 | 26 | 32 | 3.3259 | 0.124 | 2668.0 |
| finetune_lr2e-4_ep60_s1 | finetune | 0.0002 | 30 | 36 | 3.2460 | 0.138 | 2668.2 |
| finetune_lr2e-4_ep60_s2 | finetune | 0.0002 | 27 | 33 | 3.3276 | 0.125 | 2670.8 |

## Prompt overlap: WER (%) on prompts seen vs not seen in training

| Test group | Prompt in train? | Utts | Baseline | Fine-tuned | Adapter | Adapter − FT (95% CI) |
|---|---|---|---|---|---|---|
| All | any | 1496 | 64.43 | 27.33 | 33.99 | +6.65 (+5.14 to +8.04) |
| All | yes | 1381 | 65.01 | 25.59 | 31.24 | +5.65 (+4.01 to +7.19) |
| All | no | 115 | 58.15 | 46.33 | 63.90 | +17.57 (+11.48 to +24.04) |
| Held-out speakers | any | 1319 | 61.25 | 28.42 | 35.34 | +6.92 (+5.20 to +8.58) |
| Held-out speakers | yes | 1209 | 61.67 | 26.67 | 32.47 | +5.79 (+4.19 to +7.33) |
| Held-out speakers | no | 110 | 57.14 | 45.45 | 63.31 | +17.86 (+11.65 to +24.16) |
| Seen speakers | any | 177 | 89.69 | 18.71 | 23.26 | +4.56 (+0.43 to +8.93) |
| Seen speakers | yes | 172 | 89.32 | 17.72 | 22.33 | +4.61 (+0.47 to +9.11) |
| Seen speakers | no | 5 | 120.00 | 100.00 | 100.00 | +0.00 (+0.00 to +0.00) |

If fine-tuning's lead over the adapter shrinks or disappears on new prompts, the lead comes from the fine-tuned decoder learning the TORGO prompt list rather than from better acoustics.

## Table IX candidates (held-out speakers, systems disagree)

**F03_Session3_headMic_0209** (F03, moderate)

- Reference: HE FURTHER PROPOSED GRANTS OF AN UNSPECIFIED SUM FOR EXPERIMENTAL HOSPITALS
- baseline: HE FURTHER PROPOSED GRANT OF HER ON SPECIFIED THUMB FOR A SWEARING FROM A HATH ROLLS  (11 word errors)
- finetune: HE FURTHER PROPOSED GRANTS OF AN UNSPYCIFIED SUM FOR EXPLORING THE HOSPITALS  (3 word errors)
- adapter: HE FURTHER PROPOSED GRANTS OF THE UNSPECIFIED SUM FOR EXPLAINING THE HOSPITAL  (4 word errors)

**F03_Session3_headMic_0090** (F03, moderate)

- Reference: ALUMINUM SILVERWARE CAN OFTEN BE FLIMSY
- baseline: A LONE MOTHER SO RARE CANNOT OFTEN BE FLINSY  (7 word errors)
- finetune: ALUMINUM SILVERWARE CAN OFTEN BE FLIMSY  (0 word errors)
- adapter: ALUMINA SILVERWARE CAN OFTEN BE FLIMSY  (1 word errors)

**F03_Session1_headMic_0096** (F03, moderate)

- Reference: DON'T ASK ME TO CARRY AN OILY RAG LIKE THAT
- baseline: DON'T MASS ME TO CARRY IN OR IT ORLEY BRAGLIGHT  (6 word errors)
- finetune: DON'T ASK ME TO CARRY AN OILY RAG LIKE THE  (1 word errors)
- adapter: DON'T ASK ME TO CARRY AN OILY RAG LIKE THAT  (0 word errors)

**F03_Session2_headMic_0055** (F03, moderate)

- Reference: MOTHER SEWS YELLOW GINGHAM APRONS
- baseline: MY VERSES YORE DEHOM A PRINCE  (6 word errors)
- finetune: MOTHER SEWS YELLOW GINGHAM APRONS  (0 word errors)
- adapter: MOTHER SEWS SEVERAL GINGHAM APRONS  (1 word errors)

**M03_Session2_headMic_0029** (M03, mild)

- Reference: EXCEPT IN THE WINTER WHEN THE OOZE OR SNOW OR ICE PREVENTS
- baseline: EXCEPT IN THE WINTER WHEN THE LOSER SNOW ARE ICE PREVENTS  (3 word errors)
- finetune: EXCEPT IN THE WINTER WHEN THE OOZE OR SNOW OR ICE PREVENTS  (0 word errors)
- adapter: EXCEPT IN WINTER WHEN THE OO STREAM OR ICE PREVENTS  (4 word errors)

**M03_Session2_headMic_0117** (M03, mild)

- Reference: DON'T ASK ME TO CARRY AN OILY RAG LIKE THAT
- baseline: THOR ASKED ME TO CARRY AN EARLY RAG LIKE BAT  (4 word errors)
- finetune: FOR ASKED ME TO CARRY AN OILY RAG LIKE BAT  (3 word errors)
- adapter: BUT ASK ME TO CARRY AN OILY RAG LIKE THAT  (1 word errors)

**M03_Session2_headMic_0155** (M03, mild)

- Reference: YOU'RE USED TO BEING ON THE FIELD
- baseline: YOU ARE USED TO BE ON THE FIELD  (3 word errors)
- finetune: YOU ARE USED TO BEING ON THE FIELD  (2 word errors)
- adapter: YOU'RE USED TO BEING ON THE FIELD  (0 word errors)

**M03_Session2_headMic_0275** (M03, mild)

- Reference: BEFORE THURSDAY'S EXAM REVIEW EVERY FORMULA
- baseline: BEFORE THURS DAYS EXAMINE READ REVIEW EVERY FORMULA  (4 word errors)
- finetune: FOUR THURSDAY'S EXAM REVIEW EVERY FORMULA  (1 word errors)
- adapter: BEFORE THURSDAY'S EXAM WOULD REVIEW EVERY FORMULA  (1 word errors)

**M04_Session2_headMic_0024** (M04, severe)

- Reference: GIVING THOSE WHO OBSERVE HIM A PRONOUNCED FEELING OF THE UTMOST RESPECT
- baseline: GIVEN DOTE TO RAD DERON M AH POOR KNOWN FILLING A M DID THAT AM MOTRY DEATH  (16 word errors)
- finetune: GIVING THOSE WHO WRITE THEM IN AH PRONOUNCED FEELING OF THE UTMOST RESPECT  (4 word errors)
- adapter: GIVING THOSE WHOS OF THE UTMOST RESPECT  (6 word errors)

**M04_Session2_headMic_0045** (M04, severe)

- Reference: WE HAVE OFTEN URGED HIM TO WALK MORE AND SMOKE LESS
- baseline: SHOULD WE ARE A ARDIN IT INDO ALL THE MORE AND TO THE MOTIVE NONE  (12 word errors)
- finetune: WE HAVE OFTEN URGED HIM TO WALK MORE AND SMOKE LESS  (0 word errors)
- adapter: WE HAVE AT AN EXPENS TO WALK MORE AND STOOP TO SPOKE LESS  (6 word errors)

**M04_Session2_headMic_0288** (M04, severe)

- Reference: THIS IS NOT A PROGRAM OF SOCIALIZED MEDICINE
- baseline: BEEN IN NO I AM ROUIND AH STRUCK THE LIDDEN MY HIND THE MADDEN  (14 word errors)
- finetune: IT IS NOT A PROMEND OF SOCIALIZED MEDICINE  (2 word errors)
- adapter: IT'S NOT A PROGRAM OF TO THE ANNOYS  (5 word errors)

**M04_Session2_headMic_0291** (M04, severe)

- Reference: NOTHING HAS BEEN DONE YET TO TAKE ADVANTAGE OF THE ENABLING LEGISLATION
- baseline: NOTHING AND HAD BEEN DONE IN DUTY TO THE HEAD ABANDONED OF THAT DIE THERE AND THROUGH THE BOON  (14 word errors)
- finetune: NOTHING HAS BEEN DONE YET TO TAKE ADVANTAGE OF THE AVAILABLE  (2 word errors)
- adapter: NOTHING HAD BEEN DONE REFLECTS TO THE OFFENDING OF THE AVAILABLE  (6 word errors)
