from masters_thesis.runner import run_pipeline_cli

SCRIPTS = {
    "create_hf_repo": "scripts/setup_scripts/create_hf_repository.py",
    "upload_datasets": "scripts/setup_scripts/upload_datasets.py",
}



def main():
    """
    Main function to run the setup scripts.
    """
    for script_name, script_path in SCRIPTS.items():
        run_pipeline_cli(SCRIPTS, description=f"Running project setup scripts sequentially ({', '.join(SCRIPTS.keys())})")

if __name__ == "__main__":
    main()
