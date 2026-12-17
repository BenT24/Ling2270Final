# Ling2270Final
Quick Start:\
To run this code, you need to have python 3.12 installed and also torch, fasttext-wheel, and spacy (with en_core_web_sm) python packages.\

NOTE: Ablations will have to be regenerated on each device as the individual ablation folders are not pushed to the repo.\

What running each file does:\
ablations - generates new files with "content" being the ablated or changed version of the text. Uses spacy library to do so. Does not need to be run for each mode, only when generating new ablations.\
utils - does not need to be run. Was used once for adding an outlet_ID to each article's JSON\
data_processing - run this file to regenerate the random and media splits for training/validation/testing.\
naive_bayes - runs the niave bayes model and selects a value for hyperperameter alpha for both media and split. Takes in ablation_name argument.\
neural_bag_of_words - runs the neural bag of words model. Takes in ablation_name argument and also takes in a lot of hyperperameters for the model.\
PoliticalCategorizationBiLSTM - an ipynb file that can run in collab notebook (requires other dependencies here) in order to run a BiLSTM model using the GPU avalible in Colab Notebooks.
