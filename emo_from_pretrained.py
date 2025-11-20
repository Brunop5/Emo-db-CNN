from dataclasses import dataclass
from typing import List, Dict, Tuple
from emo import split_by_speakers, load_npz

import glob
import os

import librosa
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    Trainer,
    TrainingArguments,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CLASSES = ["anger", "boredom", "disgust", "fear", "happy", "neutral", "sadness"]
label2id = {label: idx for idx, label in enumerate(CLASSES)}
id2label = {idx: label for label, idx in label2id.items()}

# Paths
BASE_DIR = "data-speakers"
NPZ_GLOB = "data-speakers/**/*.npz"
DEFAULT_MODEL = "firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3"
OUTPUT_DIR = "wav2vec2-emo-db"


# ---------------------------------------------------------------------------
# Dataset utilities
# ---------------------------------------------------------------------------


@dataclass
class EMOdbDataset(Dataset):
    """PyTorch dataset that loads raw audio from NPZ files and prepares features."""

    file_paths: List[str]
    feature_extractor: AutoFeatureExtractor
    label2id: Dict[str, int]
    max_duration: float = 30.0

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        npz_path = self.file_paths[idx]
        # print(self.file_paths, "xdddd")
        data = np.load(npz_path, allow_pickle=True)

        audio = data["AUDIO_DATA"].astype(np.float32)
        sample_rate = int(data.get("AUDIO_SAMPLE_RATE", 16000))

        if sample_rate != self.feature_extractor.sampling_rate:
            audio = librosa.resample(
                audio,
                orig_sr=sample_rate,
                target_sr=self.feature_extractor.sampling_rate,
            )

        max_length = int(self.feature_extractor.sampling_rate * self.max_duration)
        if len(audio) > max_length:
            audio = audio[:max_length]
        else:
            audio = np.pad(audio, (0, max_length - len(audio)))

        inputs = self.feature_extractor(
            audio,
            sampling_rate=self.feature_extractor.sampling_rate,
            return_tensors="pt"
        )

        # ⚠ Rename key to "input_values" for Trainer
        item = {"input_features": inputs["input_features"].squeeze(0)}
        label_name = str(data["emo"])
        item["labels"] = torch.tensor(self.label2id[label_name], dtype=torch.long)
        return item



# ---------------------------------------------------------------------------
# Training / evaluation helpers
# ---------------------------------------------------------------------------

def compute_metrics(eval_pred):
    predictions = np.argmax(eval_pred.predictions, axis=1)
    accuracy = accuracy_score(eval_pred.label_ids, predictions)
    return {"accuracy": accuracy}


def fine_tune(
    model_name: str = DEFAULT_MODEL,
    output_dir: str = OUTPUT_DIR,
    num_train_epochs: int = 15,
):
    
    file_paths, labels, speakers = load_npz(BASE_DIR)
    print("Loaded samples:", len(file_paths))

    #train_data, val_data, test_data = train_val_test_split(list(zip(file_paths, labels)), split_ratio=(0.7, 0.15, 0.15), seed=42)
    train_data, val_data, test_data = split_by_speakers(list(zip(file_paths, labels, speakers)))

    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model = AutoModelForAudioClassification.from_pretrained(
        model_name,
        num_labels=len(CLASSES),
        label2id=label2id,
        id2label=id2label,
        ignore_mismatched_sizes=True,
    )
    # Freeze all base model parameters to reduce memory usage
    for param in model.base_model.parameters():
        param.requires_grad = False

    for param in model.classifier.parameters():  # adjust if your head has a different name
        param.requires_grad = True

    train_dataset = EMOdbDataset(train_data, feature_extractor, label2id)
    val_dataset = EMOdbDataset(val_data, feature_extractor, label2id)
    test_dataset = EMOdbDataset(test_data, feature_extractor, label2id)

    print(train_dataset[0].keys())

    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1,
        num_train_epochs=num_train_epochs,
        learning_rate=1e-5,
        warmup_ratio=0.1,
        fp16=False,
        logging_steps=25,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(output_dir)
    feature_extractor.save_pretrained(output_dir)

    print("Evaluating on the held-out test set...")
    metrics = trainer.evaluate(test_dataset)
    print(f"Test accuracy: {metrics['eval_accuracy']:.3f}")

    return model, feature_extractor, test_dataset


# ---------------------------------------------------------------------------
# Inference utilities (reuse fine-tuned model)
# ---------------------------------------------------------------------------

def preprocess_audio(audio_array, feature_extractor, max_duration=30.0):
    max_length = int(feature_extractor.sampling_rate * max_duration)
    if len(audio_array) > max_length:
        audio_array = audio_array[:max_length]
    else:
        audio_array = np.pad(audio_array, (0, max_length - len(audio_array)))

    inputs = feature_extractor(
        audio_array,
        sampling_rate=feature_extractor.sampling_rate,
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )
    return inputs


def predict_emotion(audio_array, model, feature_extractor, id2label, max_duration=30.0):
    inputs = preprocess_audio(audio_array, feature_extractor, max_duration)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    predicted_id = torch.argmax(logits, dim=-1).item()
    predicted_label = id2label[predicted_id]

    return predicted_label


def evaluate_zero_shot(model, feature_extractor):
    """Evaluate (zero-shot) model accuracy on EMO-DB."""
    npz_files = glob.glob(NPZ_GLOB, recursive=True)
    predictions, targets = [], []

    for npz_path in npz_files:
        data = np.load(npz_path, allow_pickle=True)
        audio = data["AUDIO_DATA"].astype(np.float32)
        sample_rate = int(data.get("AUDIO_SAMPLE_RATE", 16000))

        if sample_rate != feature_extractor.sampling_rate:
            audio = librosa.resample(
                audio, orig_sr=sample_rate, target_sr=feature_extractor.sampling_rate
            )

        label = predict_emotion(audio, model, feature_extractor, id2label)
        predictions.append(label)
        targets.append(str(data["emo"]))

    accuracy = accuracy_score(targets, predictions)
    print(f"Zero-shot accuracy: {accuracy:.3f}")
    print(classification_report(targets, predictions))
    return accuracy


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # # 1) Optionally evaluate zero-shot performance
    # base_model = AutoModelForAudioClassification.from_pretrained(DEFAULT_MODEL)
    # base_feature_extractor = AutoFeatureExtractor.from_pretrained(DEFAULT_MODEL)
    # evaluate_zero_shot(base_model, base_feature_extractor)

    # 2) Fine-tune on EMO-DB
    finetuned_model, finetuned_extractor, test_dataset = fine_tune(DEFAULT_MODEL, OUTPUT_DIR)

    # 3) Evaluate fine-tuned model on the test set with detailed metrics
    trainer = Trainer(model=finetuned_model)
    predictions = trainer.predict(test_dataset)
    preds = np.argmax(predictions.predictions, axis=1)
    targets = predictions.label_ids
    print("Fine-tuned classification report:")
    print(classification_report(targets, preds, target_names=CLASSES))
