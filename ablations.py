import spacy
nlp = spacy.load('en_core_web_sm')

# TODO: what should the masks be?
# e.g. entity_types = {"PERSON": "<PERSON_TAG>", "ORG": "<ORG_TAG>"}
ABLATION_METHODS = [
    "mask_person",
    "mask_org",
    "mask_location",
    "remove_entities",
    "keep_entities_only",
    "keep_entities_with_gaps",
    "mask_words",
    "remove_words",
    "keep_words_only"
]


# named entity ablations
def ablate_entities(text, entity_types, mode):
    doc = nlp(text)
    entities = [ent for ent in doc.ents if ent.label_ in entity_types]

    if mode == "mask":
        for ent in reversed(entities):
            text = (text[:ent.start_char] + entity_types[ent.label_] + text[ent.end_char:])

    elif mode == "remove":
        for ent in reversed(entities):
            text = (text[:ent.start_char] + text[ent.end_char:])

    elif mode == "keep_entities_only":
        text = " ".join(ent.text for ent in entities)

    elif mode == "keep_entities_with_gaps":
        new_text = []
        prev_end = 0
        for ent in entities:
            gap_length = ent.start - prev_end
            new_text.append(get_gap_size(gap_length))
            new_text.append(ent.text)
            prev_end = ent.end
        new_text.append(get_gap_size(len(doc) - prev_end))
        text = " ".join(new_text)

    return text


# TODO: what are reasonable lengths for each category?
# categorize the number of tokens separating entities
def get_gap_size(length):
    if length == 0:
        return "<NO_GAP>"
    elif length < 5:
        return "<SMALL_GAP>"
    elif length < 10:
        return "<MEDIUM_GAP>"
    elif length < 20:
        return "<LARGE_GAP>"
    else:
        return "<HUMONGOUS_GAP>"


# ablate specific user-provided words
def ablate_words(text, words, mode):
    doc = nlp.make_doc(text)
    words = {word.lower() for word in words}
    tokens = [token for token in doc if token.text.lower() in words]

    if mode == "mask":
        for token in reversed(tokens):
            text = (text[:token.idx] + "<WORD_TAG>" + text[token.idx + len(token.text):])

    elif mode == "remove":
        for token in reversed(tokens):
            text = text[:token.idx] + text[token.idx + len(token.text):]

    elif mode == "keep_words_only":
        text = " ".join(token.text for token in tokens)

    return text


# apply selected ablations (in the list methods) to the articles
def apply_ablations(articles, section, methods, words=None):
    if not methods:
        return articles

    entity_types = {}  # only for masking
    entity_mode = "mask"
    word_mode = None

    for method in methods:
        if method == "mask_person":
            entity_types["PERSON"] = "<PERSON_TAG>"
        elif method == "mask_org":
            entity_types["ORG"] = "<ORGANIZATION_TAG>"
        elif method == "mask_location":
            entity_types["GPE"] = "<LOCATION_TAG>"
            entity_types["LOC"] = "<LOCATION_TAG>"

        elif method == "remove_entities":
            entity_mode = "remove"
        elif method == "keep_entities_only":
            entity_mode = "keep_entities_only"
        elif method == "keep_entities_with_gaps":
            entity_mode = "keep_entities_with_gaps"

        elif method == "mask_words":
            word_mode = "mask"
        elif method == "remove_words":
            word_mode = "remove"
        elif method == "keep_words_only":
            word_mode = "keep_words_only"

    # for removal and extraction, use all supported entity types
    if entity_mode != "mask":
        if entity_types:
            raise ValueError("Cannot combine entity masking with removal or extraction.")
        entity_types = {"PERSON", "ORG", "GPE", "LOC"}

    new_articles = {}

    for article_ID, article in articles.items():
        new_article = article.copy()
        text = article[section]

        if entity_types:
            text = ablate_entities(text, entity_types, entity_mode)
        if word_mode:
            text = ablate_words(text, words, word_mode)

        new_article[section] = text
        new_articles[article_ID] = new_article

    return new_articles
