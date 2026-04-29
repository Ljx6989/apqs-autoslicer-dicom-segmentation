# Privacy and Data Handling

This public repository does not include patient data.

The following files are intentionally ignored by `.gitignore`:

- DICOM files
- NIfTI and NRRD outputs
- `.seg.nrrd` masks
- patient metadata spreadsheets
- runtime logs
- local GUI settings
- generated output folders

## Recommended Use

- Keep patient data in a local, access-controlled workspace.
- Use de-identified patient folder names when preparing demos.
- Do not commit trained weights if they are restricted by institutional policy.
- Review exported screenshots before publishing competition materials.

## Clinical Boundary

AP-QS AutoSlicer is an engineering prototype. It does not replace radiology diagnosis, clinical scoring, or treatment decisions.
