from data_processing import *
import math

# Creatures a bag of words counts dictionary based on a given section of an article, like the title or the text
def articlesToCounts(articles, section):
    counts = {0: {}, 1: {}, 2: {}}
    for id in articles:
        article = articles[id]
        bias = int(article["bias"])
        for word in cleanString(article[section]).split():
            if word in counts[bias]:
                counts[bias][word] += 1
            else:
                counts[bias][word] = 1
    return counts

# Given the text from a section of an article and the counts for that section over all of the articles,
# returns most likely bias using Naive Bayes' with add-1 smoothing
def NaiveBayesBias(sectionText, counts):
    text = cleanString(sectionText).split()
    sumCounts = {bias: sum(counts[bias].keys()) for bias in counts}
    lenCounts = {bias: len(counts[bias].keys()) for bias in counts}
    probabilities = {}
    for bias in counts:
        probabilities[bias] = 0
        for word in text:
            if word in counts[bias]:
                probabilities[bias] += math.log((counts[bias][word] + 1) / (sumCounts[bias] + lenCounts[bias]))
            else:
                probabilities[bias] += math.log(1 / (sumCounts[bias] + lenCounts[bias]))
    return max(probabilities, key=probabilities.get)

if __name__ == "__main__":
    articles = get_articles()
    random_split = get_random_split()
    media_split = get_media_split()
    example = "h3RItB64L3M3HjmD"
    #print(articles[example])
    counts = articlesToCounts(articles, "title")
    print(counts[0])
    pass