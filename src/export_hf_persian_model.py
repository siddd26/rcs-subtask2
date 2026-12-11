import json
import os
import sys
import joblib
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput

SAVE_DIR = "models/farsi"
CONFIG_CANDIDATES = [
    "models/farsi/persian_subtask_b_config.json",
    "models/persian_subtask_b_config.json",
]
JOBLIB_CANDIDATES = [
    "models/farsi/farsi_e5_logreg.joblib",
    "models/persian_subtask_b_e5_logreg.joblib",
]

config_path = next((p for p in CONFIG_CANDIDATES if os.path.exists(p)), None)
joblib_path = next((p for p in JOBLIB_CANDIDATES if os.path.exists(p)), None)
if not joblib_path:
    raise FileNotFoundError("Could not find persisted Farsi LogisticRegression .joblib file.")

meta = {}
if config_path:
    with open(config_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

base_model_name = meta.get("encoder_name", "intfloat/multilingual-e5-large")
implicit_mult = float(meta.get("yes_implicit_prob_multiplier", 0.8))

modeling_code = '''import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput


class PersianE5HateSpeechConfig(PretrainedConfig):
    model_type = "persian_e5_hate_speech"

    def __init__(
        self,
        base_model_name="intfloat/multilingual-e5-large",
        hidden_size=1024,
        num_labels=3,
        yes_implicit_prob_multiplier=0.8,
        **kwargs,
    ):
        super().__init__(num_labels=num_labels, **kwargs)
        self.base_model_name = base_model_name
        self.hidden_size = hidden_size
        self.yes_implicit_prob_multiplier = yes_implicit_prob_multiplier


class PersianE5HateSpeechForSequenceClassification(PreTrainedModel):
    config_class = PersianE5HateSpeechConfig

    def __init__(self, config):
        super().__init__(config)
        base_cfg = AutoConfig.from_pretrained(config.base_model_name)
        self.encoder = AutoModel.from_config(base_cfg)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        pooled = torch.sum(token_embeddings * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        logits = self.classifier(pooled)

        probs = torch.softmax(logits, dim=-1)
        mult = torch.tensor(
            [1.0, 1.0, self.config.yes_implicit_prob_multiplier],
            device=logits.device,
            dtype=logits.dtype,
        )
        calibrated_probs = probs * mult
        calibrated_logits = torch.log(torch.clamp(calibrated_probs, min=1e-12))
        return SequenceClassifierOutput(logits=calibrated_logits)
'''

os.makedirs(SAVE_DIR, exist_ok=True)
with open(os.path.join(SAVE_DIR, "modeling_persian_e5.py"), "w", encoding="utf-8") as f:
    f.write(modeling_code)

sys.path.insert(0, SAVE_DIR)
from modeling_persian_e5 import PersianE5HateSpeechConfig, PersianE5HateSpeechForSequenceClassification

clf = joblib.load(joblib_path)
target_classes = ["no", "yes_explicit", "yes_implicit"]
cls_indices = [list(clf.classes_).index(c) for c in target_classes]

hf_config = PersianE5HateSpeechConfig(
    base_model_name=base_model_name,
    hidden_size=clf.coef_.shape[1],
    num_labels=3,
    yes_implicit_prob_multiplier=implicit_mult,
    id2label={0: "no", 1: "yes_explicit", 2: "yes_implicit"},
    label2id={"no": 0, "yes_explicit": 1, "yes_implicit": 2},
    auto_map={
        "AutoConfig": "modeling_persian_e5.PersianE5HateSpeechConfig",
        "AutoModelForSequenceClassification": "modeling_persian_e5.PersianE5HateSpeechForSequenceClassification",
    },
)

model = PersianE5HateSpeechForSequenceClassification(hf_config)
model.encoder = AutoModel.from_pretrained(base_model_name)
with torch.no_grad():
    model.classifier.weight.copy_(torch.tensor(clf.coef_[cls_indices], dtype=torch.float32))
    model.classifier.bias.copy_(torch.tensor(clf.intercept_[cls_indices], dtype=torch.float32))

model.save_pretrained(SAVE_DIR)
tokenizer = AutoTokenizer.from_pretrained(base_model_name)
tokenizer.save_pretrained(SAVE_DIR)
print("Exported Hugging Face model to:", SAVE_DIR)
