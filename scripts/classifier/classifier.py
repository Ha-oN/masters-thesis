from masters_thesis.runner import run_pipeline_cli

SCRIPTS = {
    "download_data": "scripts/classifier/download_classifier_dataset.py",
    "preprocess": "scripts/classifier/preprocess_classifier_dataset.py",
}



def main():
    """
    Main function to run the setup scripts.
    """
    for script_name, script_path in SCRIPTS.items():
        run_pipeline_cli(SCRIPTS, description=f"Running project setup scripts sequentially ({', '.join(SCRIPTS.keys())})")

if __name__ == "__main__":
    main()
