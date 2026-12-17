import spacy
import argparse
import json
import os
from data_processing import *

nlp = spacy.load('en_core_web_sm')

ENTITY_TAGS = {
    "PERSON": "PERSON_TAG",
    "ORG": "ORGANIZATION_TAG",
    "GPE": "GEOPOLITICAL_ENTITY_TAG",
    "LOC": "LOCATION_TAG",
}

# takes in text, the types of entities to ablate, and an ablation mode. It then performs the ablations.
def ablate_entities(text, operation, entity_types):
    doc = nlp(text)
    entities = [ent for ent in doc.ents if ent.label_ in entity_types]

    if operation == "mask":
        for ent in reversed(entities):
            text = (text[:ent.start_char] + ENTITY_TAGS[ent.label_] + text[ent.end_char:])

    elif operation == "keep_only":
        text = " ".join(ent.text for ent in entities)

    elif operation == "keep_only_with_gaps":
        new_text = []
        prev_end = 0
        for ent in entities:
            gap_length = ent.start - prev_end
            new_text.append(get_gap_tag(gap_length))
            new_text.append(ent.text)
            prev_end = ent.end
        new_text.append(get_gap_tag(len(doc) - prev_end))
        text = " ".join(new_text)

    return text

# ablate specific user-provided words
def ablate_words(text, operation, words):
    doc = nlp.make_doc(text)
    words = [word.lower() for word in words]
    tokens = [token for token in doc if token.text.lower() in words]

    if operation == "mask":
        for token in reversed(tokens):
            text = (text[:token.idx] + "WORD_TAG" + text[token.idx + len(token.text):])

    elif operation == "keep_only":
        text = " ".join(token.text for token in tokens)

    elif operation == "keep_only_with_gaps":
        new_text = []
        prev_end = 0
        for token in tokens:
            gap_lengh = token.i - prev_end
            new_text.append(get_gap_tag(gap_lengh))
            new_text.append(token.text)
            prev_end = token.i + 1
        new_text.append(get_gap_tag(len(doc) - prev_end))
        text = " ".join(new_text)
    return text

# categorize the number of tokens separating entities
def get_gap_tag(length):
    if length == 0:
        return "NO_GAP"
    elif length < 5:
        return "SMALL_GAP"
    elif length < 20:
        return "MEDIUM_GAP"
    elif length < 100:
        return "LARGE_GAP"
    else:
        return "HUMONGOUS_GAP"

# apply selected ablations to the article
# ablation args is one of the following: either 
# ["title_only"]
# ["entities", "mask"/"keep_only/"keep_only_with_gaps", *ENTITY_LABELS]
# ["words", "mask"/"keep_only/"keep_only_with_gaps", *WORDS]
def apply_ablations(article, ablation_args):
    if not ablation_args:
        return article

    mode = ablation_args[0]
    
    text = article["content"]

    new_article = article.copy()
    if mode == "title_only":
        text = article["title"]
    elif mode == "topic_only":
        text = article["topic"]
    elif mode == "entities":
        text = ablate_entities(text, ablation_args[1], ablation_args[2:])
    elif mode == "words":
        text = ablate_words(text, ablation_args[1], ablation_args[2:])

    new_article["content"] = text

    return new_article

# run this to create a folder with name ablation_name in data/jsons/ that has all the ablated jsons
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation_args", nargs="*")
    parser.add_argument("--ablation_name")
    args = parser.parse_args()

    articles = get_articles()
    
    dir_path = "data/jsons/" + args.ablation_name
    os.makedirs(dir_path)

    counter = 0
    for article_ID, article in articles.items():
        with open(dir_path + "/" + article_ID + ".json", "w", encoding="utf-8") as file:
            json.dump(apply_ablations(article, args.ablation_args), file, indent=2)
        counter += 1
        if counter % 200 == 0:
            print(str(counter) + " articles ablated so far")
