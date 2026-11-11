# Disability Prediction Model (HHC)

## Project Overview
This project aims to predict rare events such as disability and high-cost healthcare outcomes using advanced machine learning techniques. The dataset is highly imbalanced (~1:430 positive/negative), requiring careful design of splits, labels, and metrics to avoid patient leakage and ensure robust rare-event prediction.

## Environment & Requirements
- Python 3.10+
- All dependencies are listed in `requirements.txt`.
- Recommended: Use a virtual environment (e.g., `venv`, `conda`).
- Docker support: See `Dockerfile` (currently empty, customize as needed).

## Folder Structure & Contents

### artifacts/
Reserved for model artifacts, outputs, or experiment results. (Currently empty)

### backups/
Contains backup scripts or data. Example: `0.origin_data_maker.ipynb` for original data creation.

### config/
Configuration files for the project:
- `model.yaml`, `schema.yaml`, `settings.yaml`, `thresholds.yaml` (currently empty, to be customized for your pipeline)

### data/
- **csv_files/**: Raw and processed CSV data (e.g., `DXCCSR_v2026-1_Subin_Modified.csv`)
- **other_files/**: Placeholder for miscellaneous data
- **parquet_files/**: Chunked and processed data in Parquet format, organized by type (e.g., `actual_disability_data/`, `aggregated_visits/`, `train_df/`, etc.)
- **xlsx_files/**: Excel data files

### experiments/
- **PERIOD FINDER/**: Scripts for period-finding logic (e.g., `find_period.py`)

### flowcharts/
Reserved for project flowcharts and diagrams (currently empty)

### logs/
For log files generated during runs (currently empty)

### main.py/
Reserved for main scripts (currently empty)

### map/
Mapping and reference files for diagnosis and procedure codes:
- **CMR_v2025-1/**: SAS scripts, reference files, and user guides for CMR mapping
- **DXCCSR-v2026-1/**: SAS scripts, reference files, and notebooks for DXCCSR mapping

### markdownfiles/
Markdown documentation and results (e.g., `cross_result.md`)

### mlruns/
MLflow tracking directory (empty by default, populated during experiment runs)

### notebooks/
Jupyter notebooks for data profiling, cleaning, feature engineering, modeling, EDA, and more. Includes:
- `01_data_profiling.ipynb`, `02_clean_visit_info.ipynb`, ...
- Notebooks for mapping, longitudinal analysis, and devops
- Images and results

### output/
Output files and results (currently empty)

### research/
Research notebooks and supporting files:
- `main.ipynb`, `visist_info_nxthcosttrain2_agecleaned.ipynb`, etc.
- **Encoding/**: Notebooks for encoding and balancing techniques
- **OHE VS MHE/**: One-hot vs multi-hot encoding analysis
- **Word Embedding/**: Embedding experiments

### split_and_chunk_data/
Scripts and notebooks for splitting and chunking large datasets (e.g., `main.ipynb`)

### src/
Reserved for source code (currently empty)

### stored_procedures/
SQL scripts for data extraction and transformation (e.g., `awarded_visits_patients.sql`)

### tests/
Reserved for test scripts (currently empty)

---

## Modeling Approach
- **Rare-event prediction**: Uses class-weighted models (LightGBM, XGBoost, CatBoost) and regularized logistic regression as baselines.
- **Feature engineering**: Extensive, with attention to feature interactions and encoding.
- **Data leakage prevention**: Careful split and label design to avoid patient leakage.

## References & Further Reading
See `Suggestions.md` and `TO DO.MD` for modeling tips, references, and links to relevant literature.

## Getting Started
1. Install dependencies: `pip install -r requirements.txt`
2. Explore data and notebooks in the `notebooks/` and `research/` folders.
3. Customize configuration files in `config/` as needed.
4. Run experiments and track with MLflow (`mlruns/`).

---

For questions or contributions, please refer to the markdown files or contact the project maintainers.
