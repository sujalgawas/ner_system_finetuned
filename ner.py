import spacy
#from spacy.lang.en.stop_words import STOP_WORDS
from transformers import pipeline

#loading model for ner
nlp = spacy.load("en_core_web_trf", enable=["transformer", "ner"])
#python -m spacy download en_core_web_trf -> to downoad the above model


STOP_WORDS = nlp.Defaults.stop_words

#labels to detect key words
LABELS = {
    "ORG" : "company",
    "GPE" : "location",
    "LOC" : "location",
    "MONEY" : "salary"
}

model_path = "./saved_model/"
MODEL_NAME = "bert-base-cased"

PIPELINE = pipeline(
    "ner",
    model = model_path,
    tokenizer = MODEL_NAME,
    aggregation_strategy = "simple"
)

#function to remove stop words
def remove_stop_words(text):
    words = ""
    for word in text:
        if word not in STOP_WORDS:
            words = words + word
    
    return words
            

def ner_function(text):
    #clean_text : string of words without stop words
    #clean_text = remove_stop_words(text)
    
    result = {
        "company": [],
        "location": [],
        "salary": [],
        "skills": []
    }
    
    #chunking into docs
    doc = nlp(text)
    
    # "company","location","salary"
    for ent in doc.ents:
        if ent.label_ in LABELS:
            key = LABELS[ent.label_]
            if ent.text not in result[key]:
                result[key].append(ent.text)
    
    # skills
    results = PIPELINE(text)
    
    for r in results:
        if r["entity_group"] == "SKILL":
            result["skills"].append(r["word"])
    
    return result

if __name__ == "__main__":
    text = "Google is hiring a Backend Developer in Bangalore with salary ₹15 LPA. Skills required: Python and MongoDB."
    print(ner_function(text))
