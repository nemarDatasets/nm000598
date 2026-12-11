[![DOI](https://img.shields.io/badge/DOI-10.82901%2Fnemar.nm000598-blue)](https://doi.org/10.82901/nemar.nm000598)

# Memory related processing is the primary driver of human hippocampal theta oscillations

## What this dataset is

BIDS (derivative) iEEG dataset: Memory related processing is the primary driver of human hippocampal theta oscillations. This deposit contains 11 participant(s); 14 session label(s); 70 iEEG recording(s); task(s): crosshair, navigation, practice, simulation, storefront. Source record: https://zenodo.org/records/8058006.
NEMAR BIDS release of Zenodo record 10.5281/zenodo.8058006. The record is openly released under CC-BY-4.0 ("Creative Commons Attribution 4.0 International").

## THESE ARE PREPROCESSED TRIALS, NOT CONTINUOUS RECORDINGS
The release holds trial-level iEEG of hippocampal contacts only, after the authors' initial preprocessing and downsampling to
250 Hz. Every trial includes a 2 s (500 sample) buffer at both ends (record text: "all trial level iEEG data contains a 2
second (500 sample) buffer flanking both ends"). Each run here is one condition of one participant: its trials concatenated in
release order, so the run is discontinuous at every trial boundary (`RecordingType` = epoched). Do not analyse a run as a
continuous signal.

## Source and licence
- Zenodo: Sarah Seger, Brad C Lega, Arne D Ekstrom, "Memory related processing is the primary driver of human hippocampal theta
  oscillations" (2023), doi:10.5281/zenodo.8058006. Licence stated by the record: "Creative Commons Attribution 4.0 International"
  (CC-BY-4.0).
- Paper: Seger SE, Kriegel JLS, Lega BC, Ekstrom AD, "Memory-related processing is the primary driver of human hippocampal
  theta oscillations", Neuron (2023), doi:10.1016/j.neuron.2023.06.015.

## Contents
- 11 participants (`sub-<NN>` = release `subject_ID`), 87 hippocampal contacts in total, 70 runs.
- Sessions: `ses-env1` / `ses-env2` = release `env_version` (paradigm version: two versions of the virtual town); a participant
  whose contacts appear under both versions has two sessions (14 sessions in total). Within a session
  all contacts share the same trials (checked: trial lengths, time vectors and trial_info identical across contacts).
- Tasks: `navigation` and `simulation` (navigation-and-mental-simulation block: navigate a route between two stores of a
  virtual town, then mentally simulate it), `practice` (practice navigation), `storefront` and `crosshair` (presentation trials).
- Signal: 9.4409 h of trial signal in total, counted once per session (all channels share the time base), of which
  7.5253 h without the 2 s buffers.
- Values: runs whose release trials are all integers (int16 class, or another class holding only int16-range integers) are
  written as BrainVision INT_16 with exactly the release values; runs with non-integer release values (float64 trials in some
  files) are written as float32 (code/conversion_report.json gives the release classes per run and the number of values that
  are not exactly float32-representable; the exact release values stay in sourcedata/). Every run is read back and compared. Units, the
  reference and the preprocessing filters are not stated in the record (`n/a`); see the paper. `PowerLineFrequency` 60 (US site).
- `events.tsv`: per trial a `trial` row (whole trial incl. buffers) and a `trial_time_zero` row at the sample where the release
  time vector `*_tVect` (ms) is 0, with the release `trial_info` fields (start_store, end_store, speed, trial, catch) where given.
- Channels: `E<elec_ID>`; channels.tsv `description` gives the release anatomical label and hemisphere. No coordinates are in the
  release (electrodes.tsv x, y, z = n/a).
- `sourcedata/zenodo-8058006/`: all 87 release electrode files (MAT text-header creation day set to 01; data bytes
  identical), including the navigation positions (`nav_position`) that are not written as iEEG.

## Notes on the values

- Participant 1's channels have a median standard deviation of 770-970 against 55-210 in the other participants (values as released, units not stated); the release gives no reason. Treat its scale separately.
- The paper reports 12 iEEG participants (7 males, 5 females); the release contains 11 `subject_ID` values and does not say why one is absent.

## Ethics

The paper (Seger et al., Neuron 2023; author manuscript PMC10685603) states: "Each participants provided written informed consent to participants in the study, which was approved by the University of Texas Southwestern Medical Center Institutional Review Board." The same sentence, as printed (including its typos), is recorded in `EthicsApprovals`.

## Preprocessing in the source versus the NEMAR conversion

Done before release by the data authors (Seger, Lega and Ekstrom 2023; Zenodo record 8058006). The paper states that the iEEG was recorded with a Nihon Kohden EEG-1200 clinical system, sampled at 1000 Hz and referenced to a common intracranial contact. The record states that the recordings "underwent the initial preprocessing steps as described in the paper and were subsequently downsampled to 250Hz for the purpose of this dataset", and that every trial carries a 2 s (500 sample) buffer at both ends. Only hippocampal contacts are released. These steps are part of the source files and cannot be undone or inspected here.

Done by the NEMAR conversion (`code/dep1023e_conv.py`): the trials of each participant and condition were concatenated in release order into one run, all contacts of a participant were written as channels of one BrainVision file, and BIDS file names, sidecars and events were created. Runs whose release values are integers (5 runs) are stored as INT_16 and runs whose release values are float64 (65 runs) as float32; every value is exactly representable in the stored type, and each run was read back and compared with the release values. Nothing was filtered, resampled, re-referenced or rescaled: the 250 Hz in the sidecars is the source's rate.
