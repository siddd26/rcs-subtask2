import torch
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
