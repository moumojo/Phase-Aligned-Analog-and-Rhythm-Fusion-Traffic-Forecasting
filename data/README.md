# Processed traffic arrays

Download the processed arrays from the LLM-UTP release: https://github.com/LLM-UTP/LLM-UTP . Follow its dataset access and usage terms. The arrays are excluded from this repository.

Place the Stage 2 files in `data/stage2/`, or set `PARF_DATA_ROOT` to a folder containing `stage2/` (or the files directly).

| Dataset | Filename |
|---|---|
| BJ | bjfine-tuning.npy |
| SH | shfine-tuning.npy |
| HZ | hzfine-tuning.npy |
| PEMS03 | 03fine-tuning.npy |
| PEMS04 | 04fine-tunning.npy |
| PEMS08 | 08fine-tuning.npy |
| Bike | bikefine-tuning.npy |
| Taxi | taxifine-tuning.npy |

`04fine-tunning.npy` follows the original spelling; `04fine-tuning.npy` is accepted too. Arrays have shape `[nodes, time, channels]`; channel 0 contains the flow. Both training stages use these Stage 2 arrays. Stage 1 copies are unnecessary.

The default uses full-loaded-array Min-Max scaling, dataset-specific registered output scales, batches of 16, and the retained split boundaries implemented in `periodic.py` and `dataset_registry.py`. Set `PARF_NORM=pretest` to fit scaling only before the test period and use its exact inverse. Existing checkpoint metrics record their original scaling mode; changing normalization can change their results.
