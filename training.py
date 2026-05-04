import os
import numpy as np
import pandas as pd
import kagglehub
import re

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
    pipeline,
)

# ── Data ──────────────────────────────────────────────────────────────────────

skills_path = kagglehub.dataset_download("nitinsen001/tech-skill-dataset-with-categories")
skill_df = pd.read_csv(os.path.join(skills_path, "technical_skills.csv"))
skill_set = set(skill_df["Skill Name"].str.lower())

jobs_path = kagglehub.dataset_download("adityarajsrv/job-descriptions-2025-tech-and-non-tech-roles")
sentence_df = pd.read_csv(os.path.join(jobs_path, "job_dataset.csv"))

print("len before",len(skill_set))


#cleaning data to get more skills
for skill in sentence_df["Skills"]:
    #spliting the skills into list
    list_of_skills = re.split(";",skill)
    
    for skills in list_of_skills:
        skill_set.add(skills.strip().lower())
        
print("len after adding more skills",len(skill_set))

#commenting this out which we can use to test if we add more skills
"""
#testing if the skills are proper or not
original_set = set(skill_df["Skill Name"].str.lower())

for skill in skill_set:
    if skill not in original_set:
        print(skill)  
"""

# Label setup

label_list = ["O", "SKILL"]
label2id = {l: i for i, l in enumerate(label_list)}
id2label = {i: l for l, i in label2id.items()}

# Dataset generation

def generate_data(skill_set: set, sentence_df: pd.DataFrame) -> list[dict]:
    """
    Converts job-description rows into token/NER-tag pairs.
    Each word is labelled SKILL if it appears in the skill set, else O.
    """
    data = []
    for text in sentence_df["Responsibilities"].dropna():
        tokens = text.split()
        ner_tags = [
            "SKILL" if word.lower() in skill_set else "O"
            for word in tokens
        ]
        data.append({"tokens": tokens, "ner_tags": ner_tags})
    return data


data = generate_data(skill_set, sentence_df)
dataset = Dataset.from_list(data)

def encode_labels(example):
    example["labels"] = [label2id[tag] for tag in example["ner_tags"]]
    return example

dataset = dataset.map(encode_labels)

# Tokeniser & model

MODEL_NAME = "bert-base-cased"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(label_list),
    id2label=id2label,
    label2id=label2id,
)

# Tokenise + align labels

def tokenize_and_align_labels(examples):
    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
    )

    all_labels = []
    for i, label in enumerate(examples["labels"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        label_ids = []
        previous_word_idx = None

        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])
            else:
                label_ids.append(label[word_idx])
            previous_word_idx = word_idx

        all_labels.append(label_ids)

    tokenized_inputs["labels"] = all_labels
    return tokenized_inputs


tokenized_dataset = dataset.map(tokenize_and_align_labels, batched=True)

# Training

training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    num_train_epochs=3,
    logging_steps=10,
    save_strategy="no",
)

data_collator = DataCollatorForTokenClassification(tokenizer)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)

trainer.train()

# Save model

def save_model(model, tokenizer, save_dir: str = "./saved_model") -> None:
    """
    Saves the fine-tuned model and tokeniser to `save_dir`.
    Reload later with:
        model     = AutoModelForTokenClassification.from_pretrained(save_dir)
        tokenizer = AutoTokenizer.from_pretrained(save_dir)
    """
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Model and tokeniser saved to '{save_dir}'.")


save_model(model, tokenizer)

# Inference

ner_pipeline = pipeline(
    "ner",
    model=model,
    tokenizer=tokenizer,
    aggregation_strategy="simple",
)

text = "We are hiring a Python and React developer with TensorFlow experience"
results = ner_pipeline(text)

print("\nExtracted Skills:")
for r in results:
    if r["entity_group"] == "SKILL":
        print(r["word"])