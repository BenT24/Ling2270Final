import json
import os

# create a dictionary that maps each duplicate url to its identifier url
def create_identifier_url_dictionary():
    identifier_urls = {}

    with open("data/identifier_urls.json", "r", encoding="utf-8") as file:
        data = json.load(file)
        
        for identifier_url in data:
            for url in data[identifier_url]:
                identifier_urls[url] = identifier_url

    return identifier_urls

# add a outlet_ID field to each JSON file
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

if __name__ == "__main__":
    append_outlet_IDs_to_JSON()