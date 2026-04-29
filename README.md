# AP-QS AutoSlicer DICOM Segmentation GUI

AP-QS AutoSlicer is a Windows desktop prototype for batch CT/MR DICOM segmentation and 3D Slicer export. It was built as the engineering prototype behind the AP-QS acute pancreatitis imaging quantification workflow.

The repository focuses on the software pipeline only. It does not contain patient data, trained model weights, private hospital metadata, or clinical deployment credentials.

## What It Does

- Scans a DICOM root directory where each patient is stored in one folder.
- Groups DICOM files by `SeriesInstanceUID`.
- Detects CT/MR modality from DICOM metadata.
- Converts DICOM series to NIfTI through `dcm2niix`.
- Calls a selected `nnU-Net v2` CT or MR model for segmentation.
- Converts model predictions to `image.nrrd` and `mask.seg.nrrd` through 3D Slicer.
- Exports `segment_statistics.csv` and `run_meta.json` for traceable batch processing.
- Provides a Tkinter GUI for local workstation operation.

## AP-QS Competition Context

This code supports the AP-QS project:

> Acute pancreatitis extra-pancreatic inflammation burden assessment through CT/MR automatic segmentation, 3D quantification, score association, and physician review.

The system is designed for research and engineering demonstration. Generated masks and quantitative outputs must be reviewed by physicians and must not be used as standalone diagnosis or treatment decisions.

## Repository Layout

```text
.
|- gui_launcher.py                 # Tkinter GUI launcher
|- gui_launcher.bat                # Double-click GUI entry point
|- gui_debug.bat                   # Debug launcher
|- run_batch_nnunet_slicer.py      # Core batch pipeline
|- slicer_nifti_to_seg.py          # 3D Slicer conversion script
|- gen_label_names_from_totalseg.py
|- label_names_291.json            # Optional label mapping example
|- label_names_850.json            # Optional label mapping example
|- run.bat                         # Environment-variable command-line launcher
|- config.example.json             # Example local configuration
|- requirements.txt
|- docs/
|  |- workflow.md
|  `- privacy.md
|- examples/
|  |- run_meta_example.json
|  `- segment_statistics_example.csv
`- README.md
```

## Requirements

- Windows 10/11
- Python 3.10+
- 3D Slicer
- `dcm2niix`
- `nnU-Net v2`
- Trained CT and/or MR nnU-Net model folders

Install Python dependencies:

```bat
pip install -r requirements.txt
```

## GUI Usage

Start the GUI:

```bat
gui_launcher.bat
```

Fill in local paths:

- DICOM root
- Output root
- 3D Slicer executable
- `dcm2niix`
- `nnUNet_raw`
- `nnUNet_preprocessed`
- `nnUNet_results`
- `nnUNetv2_predict`
- CT/MR model fold paths
- CT/MR `dataset.json`
- Device: `cuda` or `cpu`

Then select the modality filter:

- `all`
- `CT`
- `MR`

Click `Run batch`.

## Command-Line Usage

Edit `run.bat` for your workstation, or call the pipeline directly:

```bat
python run_batch_nnunet_slicer.py ^
  --dicom-root "D:\path\to\patients" ^
  --output-root "D:\path\to\output" ^
  --slicer "C:\Program Files\Slicer 5.8.1\Slicer.exe" ^
  --dcm2niix "dcm2niix" ^
  --nn-raw "D:\nnunet_raw" ^
  --nn-preprocessed "D:\nnunet_preprocessed" ^
  --nn-results "D:\nnunet_results" ^
  --nnunet-predict-exe "nnUNetv2_predict" ^
  --ct-fold "D:\models\apqs_ct\fold_0" ^
  --mr-fold "D:\models\apqs_mr\fold_0" ^
  --ct-dataset-json "D:\models\apqs_ct\dataset.json" ^
  --mr-dataset-json "D:\models\apqs_mr\dataset.json" ^
  --modality-filter all
```

## Output Structure

```text
PatientA/
`- nnunet_out/
   |- CT_SeriesName/
   |  |- image.nii.gz
   |  |- mask.nii.gz
   |  |- image.nrrd
   |  |- mask.seg.nrrd
   |  |- run_meta.json
   |  `- segment_statistics.csv
   `- MR_SeriesName/
      `- ...
```

If `KEEP_ONLY_NRRD=1`, successful series outputs are reduced to final review files and metadata.

## Privacy

This repository intentionally excludes:

- patient DICOM files
- local patient metadata spreadsheets
- trained model weights
- runtime logs
- local GUI settings
- generated segmentation outputs

See [docs/privacy.md](docs/privacy.md).

## Limitations

- This is a local workstation prototype, not a PACS/RIS-integrated clinical product.
- The repository does not include trained models or validation datasets.
- Segmentation results require physician review.
- The workflow is Windows-oriented because it calls Windows executables for Slicer and dcm2niix in common use cases.

## License

MIT License.
