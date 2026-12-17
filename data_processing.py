import json
import os
import random
import re

SPLIT = {
    "training": 0.8,
    "validation": 0.1,
    "testing": 0.1
}
        
# match article IDs to their source outlets
# Outputs: dictionary with IDs as keys and data as articles
def get_articles(ablation_name=None):
    articles = {}
    if ablation_name:
        path = "data/jsons/" + ablation_name 
    else:
        path = "data/jsons/"
    for filename in os.listdir(path):
        if filename.endswith(".json"):
            with open(path + "/" + filename, "r", encoding="utf-8") as file:
                data = json.load(file)        
                articles[data["ID"]] = data
    
    return articles

# creates a random split of the articles into training, validation, test
def create_random_split(articles):
    rand_article_IDs = list(articles.keys())
    random.shuffle(rand_article_IDs)

    i1 = round(SPLIT["training"] * len(rand_article_IDs))
    i2 = i1 + round(SPLIT["validation"] * len(rand_article_IDs))

    with open("data/splits/random/training.json", "w", encoding="utf-8") as file:
        json.dump(rand_article_IDs[:i1], file, indent=4)
    with open("data/splits/random/validation.json", "w", encoding="utf-8") as file:
        json.dump(rand_article_IDs[i1:i2], file, indent=4)
    with open("data/splits/random/testing.json", "w", encoding="utf-8") as file:
        json.dump(rand_article_IDs[i2:], file, indent=4)
    
# creates a split of the articles into training, validation, test so that the articles from each media outlet is contained in only one set
# for each bias, places the news outlets in that bias using a greedy algorithm, starting with the ones with the most articles
# note that we get a pretty perfect split because there is a large tail of outlets with only 1-2 articles.
def create_media_split(articles):

    article_IDs_from_outlet = {}
    for article in articles:
        outlet_ID = articles[article]["outlet_ID"]

        if outlet_ID not in article_IDs_from_outlet:
            article_IDs_from_outlet[outlet_ID] = []
        article_IDs_from_outlet[outlet_ID].append(article)

    outlets_from_bias = {0: [], 1: [], 2: []}
    for outlet in article_IDs_from_outlet:
        counts = [0, 0, 0]
        for article in article_IDs_from_outlet[outlet]:
            counts[articles[article]["bias"]] += 1

        outlets_from_bias[counts.index(max(counts))].append(outlet)

    articles_split = [[], [], []]
    for bias in outlets_from_bias:
        num_articles = 0
        for outlet in outlets_from_bias[bias]:
            num_articles += len(article_IDs_from_outlet[outlet])

        sorted_outlets = sorted(outlets_from_bias[bias], key=lambda outlet: len(article_IDs_from_outlet[outlet]), reverse=True)

        target_training = round(SPLIT["training"] * num_articles)
        target_validation = round(SPLIT["validation"] * num_articles)
        target_testing = num_articles - target_training - target_validation

        curr_split = [0, 0, 0]

        for outlet in sorted_outlets:
            curr_delta = [target_training - curr_split[0], target_validation - curr_split[1], target_testing - curr_split[2]]
            curr_set = curr_delta.index(max(curr_delta))
            curr_split[curr_set] += len(article_IDs_from_outlet[outlet])

            for article in article_IDs_from_outlet[outlet]:
                articles_split[curr_set].append(article)

    random.shuffle(articles_split[0])
    random.shuffle(articles_split[1])
    random.shuffle(articles_split[2])

    with open("data/splits/media/training.json", "w", encoding="utf-8") as file:
        json.dump(articles_split[0], file, indent=4)
    with open("data/splits/media/validation.json", "w", encoding="utf-8") as file:
        json.dump(articles_split[1], file, indent=4)
    with open("data/splits/media/testing.json", "w", encoding="utf-8") as file:
        json.dump(articles_split[2], file, indent=4)

def get_random_split():
    random_split = []

    with open("data/splits/random/training.json", "r", encoding="utf-8") as file:
        random_split.append(json.load(file))
    with open("data/splits/random/validation.json", "r", encoding="utf-8") as file:
        random_split.append(json.load(file))
    with open("data/splits/random/testing.json", "r", encoding="utf-8") as file:
        random_split.append(json.load(file))

    return random_split

def get_media_split():
    media_split = []

    with open("data/splits/media/training.json", "r", encoding="utf-8") as file:
        media_split.append(json.load(file))
    with open("data/splits/media/validation.json", "r", encoding="utf-8") as file:
        media_split.append(json.load(file))
    with open("data/splits/media/testing.json", "r", encoding="utf-8") as file:
        media_split.append(json.load(file))

    return media_split


# removes everything but alphanumeric characters, hyphens, and spaces, then sets everything to lower case
def cleanString(text):
    text = re.sub(r'[^a-zA-Z0-9_\s]', '', text)
    return text.lower()

# running this files regenerates media and random splits
if __name__ == "__main__":
    if input("WOULD YOU LIKE TO REGENERATE MEDIA AND RANDOM TRAINING/VAlIDATION/TESTING SPLITS? (y/n): ") == "y":
        print("GENERATING SPLITS...")
        print("SPLIT USED: " + str(SPLIT))
        
        articles = get_articles()
        create_random_split(articles)
        create_media_split(articles)
    else:
        print("NOT GENERATING NEW SPLITS")
    
    print("THE RANDOM SPLIT HAS TRAINING, VALIDATION, AND TESTING SETS OF LENGTH")
    for element in get_random_split():
        print(len(element))
    print("THE MEDIA SPLIT HAS TRAINING, VALIDATION, AND TESTING SETS OF LENGTH")
    for element in get_media_split():
        print(len(element))
