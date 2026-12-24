# Data

Synthetic benchmarks (`T1`–`T8`, `S1`–`S3`) are generated directly by the experiment scripts.

For the naturalistic fMRI experiments, download the **studyforrest** dataset (*Forrest Gump*, 3 T audiovisual movie segment) from OpenNeuro:

- Dataset: `ds000113` (version `1.3.0`)
- DOI: `10.18112/openneuro.ds000113.v1.3.0`
- License: ODC Public Domain Dedication and License (PDDL)
- URL: https://openneuro.org/datasets/ds000113

Place the downloaded dataset directory under `data/` so that participant functional volumes match the paths configured in `configs/common.py`.
