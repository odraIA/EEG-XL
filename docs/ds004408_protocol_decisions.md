## Decisions, deviations and what was verified

Protocol of the ESANN paper experiments (run `20261006`). "Ran" means the claim was checked by
executing something; "inferred" means it was read from code, logs or a paper.

### Decisions

1. **Pause markers.** The word tier of the 20 TextGrids contains `sp` (1,397
   intervals per story set) and `sil` (40). Both are dropped before words are
   grouped into 50-word sequences (27,303 intervals over the 380 recordings).
   *Ran.*
2. **The token `s`.** It is not a tokenizer artefact: the aligner transcript
   itself splits clitics into their own interval, always with zero gap to the
   previous interval. Per story set: `S` 33 (possessives and "that's", "he's",
   "it's"), `T` 15 ("don't", "can't", "haven't", "aren't"), `LL` 22, `M` 5,
   `RE` 5, `VE` 2, `D` 1; 83 in total, every one a clitic. They are **merged
   back** into the host word ("boy's", "don't", "i'll"), keeping the host's
   onset, rather than dropped: dropping leaves non-words such as "don" and
   "haven" as labels. Eight clitics follow an `sp` ("I <sp> 'll"); they are
   merged into the word before the pause. `J` (2, the initial in "John J.
   McGraw") is kept as a word. 1,577 clitics merged over all recordings.
   *Ran.*
3. **Corpus size.** 11,336 words per story set after the fix, i.e. 215,384
   over 19 subjects, against 214k in d'Ascoli's Table 1. Only complete
   50-word sequences are used, as in MEG-XL, so the experiments see 206,150
   word windows in 4,123 sequences (217 distinct sequences, 1,605 distinct
   words, against their 1.6k). The last incomplete sequence of each run
   (about 9k windows in total) is not used. *Ran.*
4. **Cache.** New cache `data/cache/ds004408_word_aligned_v3`. The cache holds
   the preprocessed continuous EEG, which does not depend on the word list, so
   v3 has the same signal as v2; v2 was not opened. *Ran (v3 built); inferred
   (same signal, from the code).*
5. **Split.** `data.split_seed` fixes the partition; `seed` no longer enters
   it. `split_method=hash_rank` ranks the 217 sequences by salted hash and
   cuts at exactly 173/22/22. Primary split: `split_seed=42`, split id
   `6ad9ce08bcb5`, 20,900 test windows (16,454 in the 250-word set covering
   177 of the 250 words, 11,039 in the 50-word set covering all 50). *Ran.*
6. **Vocabulary.** Unchanged from MEG-XL: words ranked by frequency over the
   whole dataset; the 50 and 250 most frequent form the retrieval sets. Note
   that the released d'Ascoli code instead takes the 250 most frequent words
   *of the test set*, so their set has 250 words present and ours 177.
   *Inferred from their code (`TestRetrieval._get_retrieval_metrics`).*
7. **Full-vocabulary metric.** Computed afterwards from the per-window ranks;
   early stopping still monitors balanced top-10 on the 250-word set, as
   before. *Ran.*
8. **Collapse.** A run is flagged collapsed when every test window gets the
   same top-10, and near-collapsed when at most 20 distinct top-10 lists occur
   for the 250-word set. *Ran on smoke runs only.*
9. **`megxl_direct`.** MEG-XL checkpoint, EEG lookup row 2, with row 2 copied
   from the magnetometer row after loading
   (`model.init_eeg_row_from_magnetometer=true`). The load report shows the 138
   backbone tensors loaded and the sensor-type table resized from 2 to 3 rows.
   *Ran (smoke).*
10. **`megxl_eeg1`.** Only in block A, 5 seeds, as a replicate of `megxl_eeg2`.

### Deviations

1. **Data-loader workers.** `training.num_workers=6` instead of 0. With 0 the
   GPU sat idle: one job trained at 1.9 sequences/s and evaluated at 2.7; with
   6 workers it is 3.8 and 15. This is the value in MEG-XL's own Armeni config.
   It does not change the model, the loss or the optimiser, but it does change
   how the global random stream is consumed, so a run is not bit-identical to
   what `num_workers=0` would have produced. *Ran.*
2. **Held-out-run split.** Runs 3, 9, 19 for validation and 7, 8, 14 for test
   give 152/33/32 sequences, not 80/10/10. *Ran.*
3. **Window overlap in the hashed splits.** Windows are 3 s long, so the last
   words of one 50-word sequence overlap in time with the first words of the
   next one in the same run, and neighbouring sequences can fall in different
   partitions. This is inherent to the MEG-XL and d'Ascoli hashed split and is
   what the held-out-runs split of block D controls for. *Inferred.*

### Checks

| check | result | how |
|---|---|---|
| Old behaviour on (pause kept, clitics kept, threshold split, `split_seed=seed`) reproduces the old scored windows | 28,120 / 20,045 for seed 42 and 21,717 / 16,264 for seed 44, exactly as logged | ran `scripts/check_ds004408_protocol.py` |
| Same partition for seeds 42-46 at fixed `split_seed`; no sequence text in two partitions | pass, for split seeds 42, 43, 44 | ran the same script and `tests/test_ds004408_protocol_split.py` |
| No pause marker in the vocabulary | pass | ran both |
| Ranks in the prediction file reproduce the logged balanced top-10 | pass (unit test; smoke run 0.1988 / 0.0452 in both) | ran |
| One-epoch run of each condition at `train_pct=0.01` | 5 of 5 completed on split `6ad9ce08bcb5` | ran |
| Aggregation script | runs end to end on the smoke outputs | ran; the figure code has not been exercised (needs two training ratios) |
