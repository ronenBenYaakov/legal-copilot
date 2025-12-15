from datasets import load_dataset
import pandas as pd

# Load your CSV locally
df = pd.read_csv("missing_info_questions.csv")
dataset = load_dataset("csv", data_files="legal_questions_200.csv")

# Push to your existing dataset repo
dataset.push_to_hub("BadBoldozer/missing_info_questions")
