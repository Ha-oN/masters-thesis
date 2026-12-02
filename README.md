How to run the project:



1. Clone it to your computer
2. create a .env following .env.example
    - get the necessary tokens from hugging face

2. bis, if you want to redownload all the dataset
    - for the classifier data go to this website https://www.nb.no/sprakbanken/ressurskatalog/oai-nb-no-sbr-4/, then download the zip file from 2012 to 2019, then unzip them and combine them into one zip file that you put in data/raw/classifier_dataset.zip
    - you can then upload them a new hugging face repository with the name of your choice (choose the name in .env with HF_DATASET_ID), otherwise by default it will keep the naming I used.
    - use the command: `python -m scripts.setup_scripts.setup`
    - if you redownloaded all the datasets you can skip 3.

3. run `python -m scripts.download_datasets.py`to get all the data from hugging face to your local computer