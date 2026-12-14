# EEG-XL

**Transferring Long-Context MEG Pre-Training to EEG for Contextual Word Decoding**

Code for the ESANN paper *"EEG-XL: Transferring Long-Context MEG Pre-Training to EEG for Contextual Word Decoding"* (Ricardo Díaz-Peris, Vicent Botti and Alfons Juan, VRAIN, Universitat Politècnica de València).

EEG-XL adapts [MEG-XL](https://arxiv.org/abs/2602.02494), a model pre-trained by masked token prediction on 150-second windows of MEG, to EEG montages of 32 to 128 electrodes. It is pre-trained on four public EEG corpora (about 380 hours, English, Dutch and Japanese), first on reading and then on listening data, and fine-tuned for contextual word decoding on the Broderick listening dataset (OpenNeuro ds004408), which is never seen in pre-training.

## Model

![EEG-XL: (a) the model and (b) the training](assets/readme/paper_architecture.png)

EEG-XL keeps the tokenizer, backbone and objective of MEG-XL and changes only what EEG requires:

- **Input.** Recordings are filtered at 0.1–40 Hz and resampled to 50 Hz; each 3-second block is baseline-corrected, robustly scaled and clipped.
- **Montages.** Each recording is represented by its channels, their 3-D positions and a binary channel mask. Padded channels are excluded from attention and from the loss, so no interpolation to a common montage is needed.
- **Sensor embedding.** Electrode positions are normalised per recording and encoded with the MEG-XL Fourier features; the MEG orientation term is set to zero. An EEG row is added to the gradiometer and magnetometer rows of the sensor-type table, so the MEG-XL checkpoint loads unchanged; the EEG row starts as a copy of the magnetometer row.
- **Pre-training curriculum.** Masked token prediction (frozen BioCodec tokenizer, criss-cross transformer), first on reading EEG (ZuCo 2.0, Nieuwland et al.), then on listening EEG (SparrKULee, JapanEEG listening tasks).
- **Fine-tuning.** The 3-second windows (−0.5 to 2.5 s around onset) of 50 consecutive words form one 150-second input. Each window's output is pooled and mapped by an MLP to the T5-large embedding of the word with the D-SigLIP loss. A word is correct if it is among the 10 of the *M* most frequent words nearest to the prediction; we report balanced top-10 accuracy (chance 20% for *M* = 50, 4% for *M* = 250).

## Conditions

| Paper | Code label | Description |
|---|---|---|
| None | `random_init` | Randomly initialised model, fine-tuned directly |
| EEG | `eeg_from_scratch` | EEG curriculum from random weights |
| MEG-XL / EEG-emb | `megxl_eeg2` | EEG curriculum from the MEG-XL checkpoint, dedicated EEG row |
| MEG-XL direct | `megxl_direct` | MEG-XL checkpoint fine-tuned without EEG pre-training |
| Supervised baseline | `dascoli_supervised` | Re-implementation of d'Ascoli et al. (218.6 M parameters), same data, split, targets and loss |

`megxl_eeg1` reuses the magnetometer row instead of a dedicated EEG row (the ablation reported in the Results).

## Results

Broderick dataset: 19 participants, 128 electrodes, 1,605 word types. The 217 distinct 50-word sequences are hashed by their text into training, validation and test (173/22/22). Balanced top-10 accuracy (%), mean ± s.e.m. over seeds (five seeds at 100%, three at 13%). "Full": all 1,605 word types. Chance: 20, 4 and 0.6%.

| Model | 50 words, 13% | 250 words, 13% | 50 words, 100% | 250 words, 100% | Full, 100% |
|---|---:|---:|---:|---:|---:|
| None | 20.0 ± 0.0 | 3.7 ± 0.4 | 19.9 ± 0.1 | 3.5 ± 0.3 | 0.4 ± 0.1 |
| EEG | 52.7 ± 1.9 | 15.7 ± 0.6 | 62.5 ± 0.3 | 23.0 ± 0.2 | 7.9 ± 0.1 |
| MEG-XL direct | 57.3 ± 0.8 | 17.1 ± 0.3 | 62.6 ± 0.4 | 22.8 ± 0.5 | 8.2 ± 0.2 |
| MEG-XL / EEG-emb | 56.3 ± 0.8 | 16.5 ± 0.8 | 64.6 ± 0.5 | 22.7 ± 0.4 | 8.5 ± 0.2 |
| *MEG-XL on MEG, MEG-MASC* | 47.0 ± 0.9 | 16.8 ± 0.4 | 46.4 ± 1.3 | 16.8 ± 1.7 | – |
| *MEG-XL on MEG, Armeni* | 54.9 ± 0.5 | 19.7 ± 0.3 | 61.2 ± 0.4 | 25.4 ± 0.1 | – |

The last two rows are published MEG-XL results on MEG (Jayalath et al., 2026).

- Pre-training makes the task learnable: from random weights the same architecture stays at chance in all 26 runs, at any data size. EEG pre-training adds 42.6 and 19.5 percentage points (pp) over 50 and 250 words.
- The supervised baseline is outperformed by the EEG model by +24.9 pp (50 words) and +13.0 pp (250 words), with fewer parameters (158 M vs. 218.6 M).
- With all labels, MEG-XL fine-tuned directly matches the model pre-trained on 380 hours of EEG. Starting the curriculum from MEG-XL adds +2.1 pp over 50 words (p = 0.029), a gain that holds across splits but not over 250 words.
- Holding out whole recording runs yields similar accuracies (59.4–59.8% and 19.4–21.1%).

![Data efficiency](assets/readme/paper_data_efficiency.png)

*Balanced top-10 accuracy against the fraction of training sequences, over (a) 50 and (b) 250 words (mean, s.e.m. and single seeds).*

With little labelled data the ranking reverses: at 1% of the sequences (about ten minutes of EEG) the EEG model still reaches 29.6% and 7.0%, whereas MEG-XL / EEG-emb stays at chance up to 2% and reaches only 23.0% at 4%.

## Reproducing the experiments

All jobs run in Docker (see [`docs/SETUP.md`](docs/SETUP.md) for setup, data and checkpoint locations).

1. **Pre-training curriculum** (reading, then listening; one run per condition): `scripts/preprocess_eeg_language_curriculum.py` builds the caches and `scripts/run_eeg_language_curriculum_three_models_worker.py` trains the curricula.
2. **Fine-tuning on ds004408**: `scripts/run_ds004408_protocol_blocks.py` queues every fine-tuning of the paper, one container per job:
   - `A`: 100% of the training data, seeds 42–46;
   - `B`: 13% of the training data, 3 seeds;
   - `C`: data-efficiency curve (1, 2, 4, 7, 25, 50%), 3 seeds;
   - `D`: two more hashed splits and the held-out recording-run split, 3 seeds.

   ```bash
   python scripts/run_ds004408_protocol_blocks.py --run-id <RUN_ID> --blocks A,B,C,D --dry-run
   python scripts/run_ds004408_protocol_blocks.py --run-id <RUN_ID> --blocks A,B,C,D --gpus 0,1
   ```
3. **Supervised baseline**: `RUN_ID=<RUN_ID> GPU=0 bash scripts/run_ds004408_dascoli_baseline.sh` (config `configs/ds004408_dascoli_baseline.yaml`).
   Progress can be followed in a read-only web monitor: `docker compose -f docker-compose.ds004408-monitor.yml up -d` (port 8093).
4. **Tables, paired tests and figures**: `python scripts/aggregate_ds004408_protocol.py --root results/ds004408_protocol_matched/<RUN_ID>`.

Protocol decisions (pause markers, clitics, split, vocabulary) and the checks that were run are in [`docs/ds004408_protocol_decisions.md`](docs/ds004408_protocol_decisions.md).

## More

- This work grew out of the Master's thesis: Díaz Peris, R. (2026). *Transferencia de modelos MEG de contexto largo a EEG para clasificación de palabras en escucha natural*. Universitat Politècnica de València. [riunet.upv.es/handle/10251/240421](https://riunet.upv.es/handle/10251/240421)
- Citation: [`CITATION.cff`](CITATION.cff).
- License: [`LICENSE`](LICENSE); code derived from MEG-XL is covered by [`LICENSE_MEGXL`](LICENSE_MEGXL).

## Disclaimer

Claude appears as a contributor to this repository, but it was only used to prepare this public version from a private repository containing all my neuroscience projects.
