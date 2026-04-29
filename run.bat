@echo off
setlocal

REM AP-QS AutoSlicer command-line launcher.
REM Copy this file or set the variables below for your own workstation.
REM Do not commit patient data paths or local private model paths.

set "BATCH_ROOT=D:\path\to\dicom_patients"
set "OUTPUT_ROOT=D:\path\to\apqs_output"
set "SLICER_EXE=C:\Program Files\Slicer 5.8.1\Slicer.exe"
set "DCM2NIIX_EXE=dcm2niix"

set "nnUNet_raw=D:\nnunet_raw"
set "nnUNet_preprocessed=D:\nnunet_preprocessed"
set "nnUNet_results=D:\nnunet_results"
set "NNUNET_PREDICT_EXE=nnUNetv2_predict"

set "CT_MODEL_FOLD=D:\models\apqs_ct\fold_0"
set "MR_MODEL_FOLD=D:\models\apqs_mr\fold_0"
set "CT_DATASET_JSON=D:\models\apqs_ct\dataset.json"
set "MR_DATASET_JSON=D:\models\apqs_mr\dataset.json"

set "NNUNET_DEVICE=cuda"
set "NNUNET_DISABLE_TTA=1"
set "KEEP_TMP_DICOM=0"
set "KEEP_TMP_NNUNET=0"
set "KEEP_ONLY_NRRD=1"
set "MODALITY_FILTER=all"

python "%~dp0run_batch_nnunet_slicer.py"

endlocal
