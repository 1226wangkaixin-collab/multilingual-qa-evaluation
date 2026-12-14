"""Model and data adapter extracted from the Week 39 answerability implementation."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import Dataset
from transformers import AutoModel

MODEL_NAME = "distilbert-base-multilingual-cased"
MAX_Q_LEN, MAX_C_LEN = 48, 192

class AnswerabilityDataset(Dataset):

    def __init__(self, df, tokenizer):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        question_encoding = self.tokenizer(
            str(row["question"]),
            max_length=MAX_Q_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        context_encoding = self.tokenizer(
            str(row["context"]),
            max_length=MAX_C_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "question_ids":
                question_encoding["input_ids"].squeeze(0),

            "question_mask":
                question_encoding["attention_mask"].squeeze(0),

            "context_ids":
                context_encoding["input_ids"].squeeze(0),

            "context_mask":
                context_encoding["attention_mask"].squeeze(0),

            "label":
                torch.tensor(row["label"], dtype=torch.long),

            "lang":
                row["lang"]
        }

class BiLSTMAnswerabilityClassifier(nn.Module):

    def __init__(self, pretrained_model_name, hidden_dim=128):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            pretrained_model_name
        )

        # Freeze multilingual encoder
        for param in self.encoder.parameters():
            param.requires_grad = False

        embedding_dim = self.encoder.config.hidden_size

        self.question_lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.context_lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        repr_dim = hidden_dim * 2

        self.classifier = nn.Sequential(
            nn.Linear(repr_dim * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

    def encode_sequence(
        self,
        input_ids,
        attention_mask,
        lstm
    ):

        with torch.no_grad():
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

        embeddings = outputs.last_hidden_state

        lengths = attention_mask.sum(dim=1).cpu()

        packed_embeddings = pack_padded_sequence(
            embeddings,
            lengths,
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = lstm(packed_embeddings)

        forward = hidden[-2]
        backward = hidden[-1]

        representation = torch.cat(
            [forward, backward],
            dim=1
        )

        return representation

    def forward(
        self,
        question_ids,
        question_mask,
        context_ids,
        context_mask
    ):

        q = self.encode_sequence(
            question_ids,
            question_mask,
            self.question_lstm
        )

        c = self.encode_sequence(
            context_ids,
            context_mask,
            self.context_lstm
        )

        combined = torch.cat(
            [
                q,
                c,
                torch.abs(q - c),
                q * c
            ],
            dim=1
        )

        logits = self.classifier(combined)

        return logits
