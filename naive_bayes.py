from data_processing import *
from ablations import apply_ablations
import math
import argparse

# Creatures a bag of words counts dictionary based on a given section of an article, like the title or the text
def articlesToCounts(articles, trainingIDs):
    counts = {0: {}, 1: {}, 2: {}}
    for id in trainingIDs:
        article = articles[id]
        bias = article["bias"]
        for word in cleanString(article["content"]).split():
            if word in counts[bias]:
                counts[bias][word] += 1
            else:
                counts[bias][word] = 1
    return counts

# Given the text from a section of an article and the counts for that section over all of the articles,
# returns most likely bias using Naive Bayes' with add-alpha smoothing, and adjustable priors
def NaiveBayesBias(article, sumCounts, vocab, counts, alpha, priors={0: 1/3, 1: 1/3, 2: 1/3}):
    text = cleanString(article["content"]).split()
    

    probabilities = {}
    for bias in counts:
        probabilities[bias] = math.log(priors[bias])

        for word in text:
            if word in vocab:
                if word in counts[bias]:
                    probabilities[bias] += math.log((counts[bias][word] + alpha) / (sumCounts[bias] + len(vocab) * alpha))
                else:
                    probabilities[bias] += math.log(alpha / (sumCounts[bias] + len(vocab) * alpha))

    return max(probabilities, key=probabilities.get)

def compute_and_print_results(articles, split):
    # training (although for this network, by training we really just mean counting)
    counts = articlesToCounts(articles, split[0])

    sumCounts = {bias: sum(counts[bias].values()) for bias in counts}
    vocab = set()
    for bias in counts:
        for word in counts[bias]:
            vocab.add(word)

    # tuning hyperperameter alpha
    starting_term = 4
    scale_factor = 0.5
    alpha_scores = {}
    for i in range(11):
        alpha_scores[starting_term * pow(scale_factor, i)] = 0

    print("Testing values for hyperparameter alpha.")
    for alpha in alpha_scores:
        correctCount = 0
        for id in split[1]:
            if NaiveBayesBias(articles[id], sumCounts, vocab, counts, alpha) == articles[id]["bias"]:
                correctCount += 1

        alpha_scores[alpha] = correctCount
        print("Alpha value " + str(alpha) + " got a validation score of " + str(100 * correctCount / len(split[1])) + "%")

    alpha = max(alpha_scores, key=alpha_scores.get)
    print("An alpha value of " + str(alpha) + " was found to be optimal.")

    # testing
    correctCount = 0
    for id in split[2]:
        if NaiveBayesBias(articles[id], sumCounts, vocab, counts, alpha) == articles[id]["bias"]:
            correctCount += 1

    print("Test Set Correct: " + str(correctCount))
    print("Test Set Total: " + str(len(split[2])))
    print("Test Set Percentage: " + str(100 * correctCount / len(split[2])) + "%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation_name")
    args = parser.parse_args()

    articles = get_articles(args.ablation_name)

    random_split = get_random_split()
    media_split = get_media_split()

    print("Random Split Results:")
    compute_and_print_results(articles, random_split)

    print("Media Split Results:")
    compute_and_print_results(articles, media_split)
