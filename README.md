# Source-space EEG and temporal decoding

EEG preprocessing was performed in EEGLAB. Source reconstruction was performed in Brainstorm using sLORETA.
The workflow starts with the exported cortical parcel time series.

## Input and setup

Use MATLAB with EEGLAB, FIRfilt and the Signal Processing Toolbox. Add the matrices, eeglab, networks, filter and features folders to the MATLAB path. In MATLAB set EEG_DATA to an empty working directory outside this repository and EEG_SCOUTS to the parent of both condition directories. If EEG_SCOUTS is unset, the input defaults to the scouts directory under EEG_DATA.

Each MAT file contains a real Value matrix with 100 parcels sampled at 1 kHz. The first 2,000 samples are used. The first poststimulus sample is 1,001. The row order must match the parcel ranges in average_networks.m. Group codes are 1 for ACS, 2 for aICAS and 3 for HC. Directory indices may differ from subject identifiers. Subject and trial identifiers come from the filename.

~~~text
<EEG_SCOUTS>/consistent/<group>/subject<index>/<id>_consistent_trial<nnn>_scout_timeseries.mat
<EEG_SCOUTS>/inconsistent/<group>/subject<index>/<id>_inconsistent_trial<nnn>_scout_timeseries.mat
~~~

The directory names consistant and inconsistant are also recognized. Use one spelling per condition. Keep the condition codes in filenames unchanged.

## MATLAB

~~~matlab
setenv('EEG_DATA',workDirectory);
setenv('EEG_SCOUTS',scoutDirectory);
extract_matrix('consistent');
extract_matrix('inconsistent');
convert_set;
average_networks;
filter_bands;
kdede;
lowpower;
MI;
wpli;
~~~

- **matrices** — Extract matrices and write a trial ID manifest per condition. Use fresh output directories to prevent mixing runs.
- **eeglab** — Run convert_set. Optional labels.mat contains one cell array of 100 labels in scout order. Otherwise the script assigns numeric ROI names.
- **networks** — Run average_networks in the supplied parcel order (CON, DMN, DAN, LIM, SVAN, SMN, VN).
- **filter** — Run filter_bands.
- **features** — Run kdede, lowpower, wpli and MI separately. kde_core.py contains the CPU reference and CUDA implementation. The bandwidth coefficient is 1.2.

## Python

Run commands from the repository root with Python 3.11 or later. Set EEG_DATA in the shell as well. The examples use Bash syntax. In PowerShell use $env:EEG_DATA. Keep inputs and generated results outside the repository. Before assembly, the program checks the exact trial keys in the manifest against the matrices, SET files, network signals, filtered signals, KDEDE and requested feature files. Use --check-only to verify filenames without writing a tensor. This check cannot detect trials absent from the original export.

- **connectivity** — Build a trial tensor per setting. Each NPZ stores X (trial by node by window), group, uid and trial. Supported metrics are kdede, lowpower, wpli, MI, PLV, ciPLV, iCoh, wPLI2, AEC, AECc and dCor. The seven Python connectivity metrics use 200 ms windows and a 50 ms step.
- **models** — The model and optimizer definitions are imported by the validation scripts.
- **validation** — Leave-one-subject-out validation returns trial scores. The second group is positive. BA averages participant accuracies within classes and then averages classes. AUC pools trial scores. Run seeds 2026, 2027 and 2028 separately. CNN and TCN expect seven nodes and 17 windows. The optional grid.py command takes a data directory and an output CSV and runs 180 settings with three seeds.
- **ablation** — Run component, network, window and feature controls in a new output directory.
- **permutation** — The permutation script refits every fold for each of 1,000 participant-label permutations and reports the one-sided p value at completion.
- **statistics** — Network contrasts use ACS minus HC. Supply two prediction files with identical trial keys for paired bootstrap intervals on fixed predictions. Differences are first minus second.
- **cognition** — Clinical CSV columns are subject_uid, age, gender, education, hypertension, diabetes, smoking, alcohol, TMTA, TMTB, RT and RT2. Use <group>_<id> as subject_uid, numeric covariates and congruent and incongruent mean response times in ms for RT and RT2. BH3 covers the global mean, DAN and DMN. BH7 and BH119 cover separate network and window families. conditions.py fits HC3 models with and without RT terms.
- **aggregation** — Parcel-first aggregation takes matching trial keys and a directory of 100-row matrices. Use its output with the cognition scripts.
- **scalp** — Supply a trial by electrode by 1,000 sample poststimulus array per subject and condition, with matching X,Y,Z coordinates in mm. Output layers are voltage and CSD (m=4, m=3) at 1–80 Hz.

## Examples

~~~bash
python -m pip install -r requirements.txt
python connectivity/assemble.py "$EEG_DATA" con.npz
python connectivity/assemble.py "$EEG_DATA" inc.npz --condition inconsistent
python validation/loso.py con.npz ug.csv --model UG-TCN --pair 1 3 --seed 2026
python validation/loso.py con.npz tcn.csv --model TCN
python ablation/ablate.py con.npz controls
python permutation/permutation.py con.npz null.csv
python statistics/statistics_eeg.py con.npz effects.csv
python statistics/paired.py ug.csv tcn.csv
python cognition/correlation.py con.npz clinical.csv TMTB correlations.csv
python cognition/conditions.py con.npz inc.npz clinical.csv contrasts.csv
python aggregation/parcel_first.py con.npz "$EEG_DATA/matrices/consistent" parcel.npz
python scalp/spectrum.py epochs.npy coordinates.csv psd.npy
~~~
