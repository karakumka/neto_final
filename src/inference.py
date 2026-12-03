import torch
import pandas as pd
from functools import lru_cache
from transformers import AutoTokenizer, AutoModelForSequenceClassification


MODEL_PATH = "models/deberta_absa_ft"
CLASS_NAMES = ["negative", "neutral", "positive"]


@lru_cache(maxsize=1)
def load_models():

   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
   model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(device)

   model.eval()

   return model, tokenizer, device


def predict_sentiment(data: pd.DataFrame, batch_size: int = 8) -> pd.DataFrame:

    result = data.copy()

    if result.empty:
        result["predicted_target"] = pd.Series(dtype="int64")
        result["predicted_sentiment"] = pd.Series(dtype="object")

        for sentiment in CLASS_NAMES:
            result[f"proba_{sentiment}"] = pd.Series(dtype="float64")

        return result
    
    model, tokenizer, device = load_models()
    all_probabilities = []

    with torch.inference_mode():
        for start in range(0, len(result), batch_size):
            batch = result.iloc[start:start + batch_size]
            inputs = tokenizer(batch["text"].tolist(), text_pair=batch["company_name"].tolist(), padding=True, truncation="only_first", 
                               max_length=512, return_tensors="pt")
            inputs = {name: tensor.to(device) for name, tensor in inputs.items()}

            logits = model(**inputs).logits

            probabilities = torch.softmax(logits, dim=-1)
            all_probabilities.append(probabilities.cpu())

    probabilities = torch.cat(all_probabilities).numpy()
    predicted_ids = probabilities.argmax(axis=1)
    result["predicted_target"] = predicted_ids - 1
    target_to_sentiment = {-1: "negative", 0: "neutral", 1: "positive"}
    result["predicted_sentiment"] = (result["predicted_target"].map(target_to_sentiment))

    for class_id, sentiment in enumerate(CLASS_NAMES):
        result[f"proba_{sentiment}"] = probabilities[:, class_id]

    return result