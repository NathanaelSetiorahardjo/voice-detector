# Experiment log

Every reported number goes here. EER in %, mean ± sd over seeds.
Columns: test sets are In-the-Wild (ITW), MLAAD held-out (MLAAD-H), Indonesian clean (ID), Indonesian phone (ID-ph).

| ID | Config | Train | Seeds | Dev EER | ITW EER | MLAAD-H EER | ID EER | ID-ph EER | Commit | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1a | configs/e1_logspec_cnn.yaml | T1 | | | | | | | | |
| E1b | configs/e1_aasist.yaml | T1 | | | | | | | | |
| E2 | configs/e2_xlsr_aasist.yaml | T1 | | | | | | | | |

## Latency
| Date | GPU | Whisper | Backend | Encoder ms/window | Full decode ms/window | Fits 2 s? |
| --- | --- | --- | --- | --- | --- | --- |
