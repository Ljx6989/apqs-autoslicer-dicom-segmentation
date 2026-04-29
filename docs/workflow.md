# Workflow

AP-QS AutoSlicer runs a local batch pipeline:

```text
DICOM patient folders
  -> series grouping by SeriesInstanceUID
  -> modality detection from DICOM tag (0008,0060)
  -> dcm2niix conversion
  -> nnU-Net v2 CT/MR prediction
  -> 3D Slicer conversion
  -> image.nrrd + mask.seg.nrrd
  -> segment_statistics.csv + run_meta.json
```

## Key Design Points

- The GUI is a launcher, not a model training tool.
- CT and MR can use different model folders and `dataset.json` files.
- `run_meta.json` records the main runtime parameters for traceability.
- `segment_statistics.csv` provides quantitative outputs that can be merged into downstream AP-QS reporting.

## Physician Review Boundary

The generated segmentation is intended for review in 3D Slicer. The output is a quantification aid and must be checked by trained clinicians before clinical interpretation.
