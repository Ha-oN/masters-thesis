# Master's Thesis: AI & Liquid Content

Reproducible data ingestion, preprocessing, and modeling pipeline for dynamic multi-modal liquid content.

## Project Structure

```text
masters-thesis/
├── .env.example          # Environment variable template
├── CITATION.cff          # Academic citation metadata
├── pyproject.toml        # Editable package configuration
├── requirements.txt      # Python dependencies
├── data/
│   ├── sample/           # Small tracked sample dataset
│   ├── raw/              # Local raw .zip archives (ignored by Git)
│   └── processed/        # Cleaned splits (ignored by Git)
├── src/                  # Reusable library modules (hf_storage, runner, etc.)
└── scripts/              # CLI entry points & setup orchestrators

---

## How to Run the Project

### 1. Clone & Set Up the Environment
Clone the repository to your computer, create a virtual environment, and install the project dependencies:

```bash
git clone https://github.com/<your-username>/masters-thesis.git
cd masters-thesis

python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
```

### 2. Configure Environment Variables
Create a `.env` file in the project root based on `.env.example`:

```bash
cp .env.example .env
```

Open `.env` and fill in the required values:
* `HF_TOKEN`: Your Hugging Face access token (get this from your Hugging Face account settings).
* `HF_DATASET_ID`: The target Hugging Face dataset repository (keep the default ID in `.env.example` to download the existing dataset, or set your own `username/repo-name` if uploading a new copy in Option B).

---

### 3. Get the Data (Choose Option A or Option B)

#### Option A: Standard Setup — Download Pre-Packaged Data from Hugging Face (Recommended)
Run the download script to pull the datasets from Hugging Face directly to your local `data/raw/` folder:

```bash
python -m scripts.download_datasets
```

#### Option B: Rebuild Raw Datasets from Source (Språkbanken)
If you want to redownload and package the raw source datasets from scratch instead of using Option A *(more datasets will be added here as the thesis progresses)*:

1. **Classifier dataset:** Go to the [National Library of Norway (Språkbanken) Resource Catalog](https://www.nb.no/sprakbanken/ressurskatalog/oai-nb-no-sbr-4/).
2. Download the `.zip` archives covering **2012 to 2019**.
3. Unzip them and combine their contents into a single archive placed at:
   ```text
   data/raw/classifier_dataset.zip
   ```
4. *(Optional)* To upload this archive to your own Hugging Face dataset repository, set your chosen `username/repo-name` in `.env` under `HF_DATASET_ID` (otherwise it will use the default naming).
5. Run the setup pipeline to create the repository and upload the dataset:
   ```bash
   python -m scripts.setup_scripts.setup
   ```

*(If you completed Option B, you already have the local raw data and can skip Option A).*

---

## Citation

If you use this codebase or dataset pipeline in your research, please cite it using the metadata in [`CITATION.cff`](./CITATION.cff) or by clicking **"Cite this repository"** in the right-hand sidebar on GitHub.