# Source-space low-gamma dynamics and graph-based temporal decoding in asymptomatic carotid and intracranial atherosclerotic stenosis

This repository contains the analysis code for investigating task-related cortical network activity in patients with asymptomatic carotid stenosis (ACS) and asymptomatic intracranial atherosclerotic stenosis (aICAS) during a Flanker task.

The analysis includes cortical network feature extraction, functional connectivity estimation, single-trial classification using a unidirectional graph temporal convolutional network (UG-TCN), and statistical analysis of brain–behavior associations.

## Data preprocessing

EEG preprocessing was performed in EEGLAB. Source reconstruction was performed in Brainstorm using standardized low-resolution brain electromagnetic tomography (sLORETA). The analysis starts with the cortical parcel time series exported from Brainstorm.

## Repository structure

| Directory | Description |
|---|---|
| matrices | Extraction of cortical parcel time series |
| eeglab | Conversion to EEGLAB datasets |
| networks | Aggregation of 100 cortical parcels into seven functional networks |
| filter | Frequency-band filtering |
| features | Differential entropy and spectral feature extraction |
| connectivity | Functional connectivity estimation and feature assembly |
| models | UG-TCN and baseline classifiers |
| validation | Leave-one-subject-out cross-validation |
| ablation | Network, feature and model component ablation |
| permutation | Subject-level label permutation tests |
| statistics | Group comparisons and statistical inference |
| cognition | Brain–behavior correlation analysis |
| aggregation | Sensitivity analysis of network aggregation order |
| scalp | Scalp spectral and current source density analysis |

## Requirements

- MATLAB
- EEGLAB
- Brainstorm
- Python 3.11

Python dependencies can be installed using:

    pip install -r requirements.txt

## Data availability

The data are not publicly available due to restrictions imposed by the collaborative research agreement.
