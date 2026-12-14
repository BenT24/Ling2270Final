import json
import os
import math
import torch


# create a dictionary that maps each duplicate url to its identifier url
def create_identifier_url_dictionary():
    identifier_urls = {}

    with open("data/identifier_urls.json", "r", encoding="utf-8") as file:
        data = json.load(file)

        for identifier_url in data:
            for url in data[identifier_url]:
                identifier_urls[url] = identifier_url

    return identifier_urls


# add an outlet_ID field to each JSON file
def append_outlet_IDs_to_JSON():
    identifier_urls = create_identifier_url_dictionary()
    for filename in os.listdir("data/jsons"):
        if filename.endswith(".json"):
            with open("data/jsons/" + filename, "r", encoding="utf-8") as file:
                data = json.load(file)

            if data["source_url"] in identifier_urls:
                data["outlet_ID"] = identifier_urls[data["source_url"]]
            else:
                data["outlet_ID"] = data["source_url"]

            with open("data/jsons/" + filename, "w", encoding="utf-8") as file:
                json.dump(data, file, indent=4)


# calculate article weights based on the number of articles per outlet
# return a dict mapping article IDs to their weights
def calculate_article_weights(articles, article_IDs, method="sqrt_outlet"):  # TODO: why have both articles and article_IDs?
    outlet_counts = {}
    weights = {}

    # count number of articles per outlet
    for article_ID in article_IDs:
        outlet_ID = articles[article_ID]["outlet_ID"]
        outlet_counts[outlet_ID] = outlet_counts.get(outlet_ID, 0) + 1

    # calculate individual article weights
    for article_ID in article_IDs:
        outlet_ID = articles[article_ID]["outlet_ID"]
        count = outlet_counts[outlet_ID]

        if method == "none":
            weights[article_ID] = 1.0
        elif method == "outlet":
            weights[article_ID] = 1 / count
        elif method == "sqrt_outlet":
            weights[article_ID] = 1 / math.sqrt(count)

    # normalize weights so that average article weight is 1
    normalization_factor = len(article_IDs) / sum(weights.values())

    for article_ID in weights:
        weights[article_ID] *= normalization_factor

    return weights


# load pretrained GloVe embeddings into a dictionary
def load_glove(filepath):
    word2vector = {}

    with open(filepath, "r", encoding="utf-8") as file:
        for line in file:
            line_list = line.strip().split()

            word = line_list[0]
            vector = [float(x) for x in line_list[1:]]

            word2vector[word] = torch.tensor(vector)

    return word2vector


if __name__ == "__main__":
    append_outlet_IDs_to_JSON()

