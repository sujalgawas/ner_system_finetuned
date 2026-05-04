import spacy
#from spacy.lang.en.stop_words import STOP_WORDS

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
    
    for ent in doc.ents:
        if ent.label_ in LABELS:
            key = LABELS[ent.label_]
            if ent.text not in result[key]:
                result[key].append(ent.text)
    
    return result

if __name__ == "__main__":
    text = "Google is hiring a Backend Developer in Bangalore with salary ₹15 LPA. Skills required: Python and MongoDB."
    print(ner_function(text))
