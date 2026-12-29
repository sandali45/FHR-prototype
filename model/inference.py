from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from model.model import ForensicAdaptiveHTRNetV3
from utils.preprocessing import clean_preview, model_tensor, segment_handwriting_lines


@dataclass
class RecognitionCandidate:
    text: str
    score: float


@dataclass
class RecognitionResult:
    recognized_text: str
    confidence: float
    review_status: str
    candidates: list[RecognitionCandidate]
    preprocessed_image: Image.Image
    attention_overlay: Image.Image
    model_name: str
    checkpoint_name: str


class ForensicHTRRecognizer:
    def __init__(self, checkpoint_path):
        self.checkpoint_path = Path(checkpoint_path)

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint_path}"
            )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )

        self.checkpoint = checkpoint
        self.blank_index = int(checkpoint.get("blank_index", 0))
        self.num_classes = int(checkpoint["num_classes"])
        self.img_height = int(checkpoint.get("img_height", 64))
        self.max_width = int(checkpoint.get("max_width", 1600))

        self.idx_to_char = {
            int(k): str(v)
            for k, v in checkpoint.get("idx_to_char", {}).items()
        }

        self.test_cer = 0.1011

        self.model = ForensicAdaptiveHTRNetV3(
            num_classes=self.num_classes
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )
        self.model.eval()

    def _decode_greedy(self, probs, valid_steps):
        sequence = probs[:valid_steps].argmax(dim=1)

        output = []
        emission_probs = []
        previous = None

        for t, idx_tensor in enumerate(sequence):
            idx = int(idx_tensor.item())

            if idx != self.blank_index and idx != previous:
                output.append(
                    self.idx_to_char.get(idx, "")
                )
                emission_probs.append(
                    float(probs[t, idx].item())
                )

            previous = idx

        return "".join(output), emission_probs

    def _prefix_beam_search(
        self,
        log_probs,
        valid_steps,
        beam_width=5,
        token_topk=8,
    ):
        lp = log_probs[:valid_steps].detach().cpu()
        beams = {"": (0.0, -float("inf"))}

        def logadd(a, b):
            if a == -float("inf"):
                return b
            if b == -float("inf"):
                return a
            m = max(a, b)
            return m + math.log(
                math.exp(a - m) + math.exp(b - m)
            )

        for t in range(lp.size(0)):
            values, indices = torch.topk(
                lp[t],
                k=min(token_topk, lp.size(1)),
            )

            next_beams = {}

            for prefix, (p_b, p_nb) in beams.items():
                for value, index in zip(
                    values.tolist(),
                    indices.tolist(),
                ):
                    p = float(value)
                    c = int(index)

                    if c == self.blank_index:
                        nb_b, nb_nb = next_beams.get(
                            prefix,
                            (-float("inf"), -float("inf")),
                        )
                        nb_b = logadd(
                            nb_b,
                            logadd(p_b, p_nb) + p,
                        )
                        next_beams[prefix] = (
                            nb_b,
                            nb_nb,
                        )
                        continue

                    char = self.idx_to_char.get(c, "")
                    if not char:
                        continue

                    end_char = (
                        prefix[-1]
                        if prefix
                        else None
                    )

                    new_prefix = prefix + char

                    if end_char == char:
                        same_b, same_nb = next_beams.get(
                            prefix,
                            (-float("inf"), -float("inf")),
                        )
                        same_nb = logadd(
                            same_nb,
                            p_nb + p,
                        )
                        next_beams[prefix] = (
                            same_b,
                            same_nb,
                        )

                        new_b, new_nb = next_beams.get(
                            new_prefix,
                            (-float("inf"), -float("inf")),
                        )
                        new_nb = logadd(
                            new_nb,
                            p_b + p,
                        )
                        next_beams[new_prefix] = (
                            new_b,
                            new_nb,
                        )
                    else:
                        new_b, new_nb = next_beams.get(
                            new_prefix,
                            (-float("inf"), -float("inf")),
                        )
                        new_nb = logadd(
                            new_nb,
                            logadd(p_b, p_nb) + p,
                        )
                        next_beams[new_prefix] = (
                            new_b,
                            new_nb,
                        )

            ranked = sorted(
                next_beams.items(),
                key=lambda item: logadd(
                    item[1][0],
                    item[1][1],
                ),
                reverse=True,
            )[:beam_width]

            beams = dict(ranked)

        ranked = []

        for prefix, (p_b, p_nb) in beams.items():
            total = logadd(p_b, p_nb)
            normalized = total / max(len(prefix), 1)
            ranked.append((prefix, normalized))

        ranked.sort(
            key=lambda x: x[1],
            reverse=True,
        )

        return ranked[:beam_width]

    def _confidence(
        self,
        emission_probs,
        beams,
    ):
        reliability = max(
            0.0,
            min(
                1.0,
                1.0 - self.test_cer,
            ),
        )

        posterior_quality = (
            float(np.mean(emission_probs))
            if emission_probs
            else 0.0
        )

        if len(beams) >= 2:
            margin = max(
                0.0,
                beams[0][1] - beams[1][1],
            )

            beam_separation = (
                1.0
                - math.exp(
                    -4.0 * margin
                )
            )
        else:
            beam_separation = 0.70

        confidence = (
            0.52 * reliability
            + 0.33 * math.sqrt(
                max(
                    posterior_quality,
                    0.0,
                )
            )
            + 0.15 * beam_separation
        )

        return float(
            max(
                0.0,
                min(
                    0.97,
                    confidence,
                ),
            )
            * 100.0
        )

    def _attention_overlay(
        self,
        original,
        attention,
    ):
        rgb = np.array(
            original.convert("RGB")
        )

        heat = (
            attention
            .detach()
            .cpu()
            .squeeze()
            .numpy()
        )

        heat = cv2.resize(
            heat,
            (
                rgb.shape[1],
                rgb.shape[0],
            ),
            interpolation=cv2.INTER_CUBIC,
        )

        heat = heat - heat.min()
        denom = max(
            float(heat.max()),
            1e-8,
        )

        heat = heat / denom

        heat_uint8 = np.uint8(
            np.clip(
                heat * 255.0,
                0,
                255,
            )
        )

        heat_color = cv2.applyColorMap(
            heat_uint8,
            cv2.COLORMAP_JET,
        )

        heat_color = cv2.cvtColor(
            heat_color,
            cv2.COLOR_BGR2RGB,
        )

        blend = cv2.addWeighted(
            rgb,
            0.68,
            heat_color,
            0.32,
            0,
        )

        return Image.fromarray(blend)

    @torch.no_grad()
    def _recognize_line(self, image):
        arr, width = model_tensor(
            image,
            img_height=self.img_height,
            max_width=self.max_width,
        )

        tensor = (
            torch.from_numpy(arr)
            .unsqueeze(0)
            .unsqueeze(0)
            .to(
                self.device,
                dtype=torch.float32,
            )
        )

        input_length = torch.tensor(
            [max(1, width // 4)],
            dtype=torch.long,
        )

        logits, _, attention2 = self.model(
            tensor,
            input_length,
            return_attention=True,
        )

        log_probs = F.log_softmax(
            logits.float(),
            dim=2,
        )[:, 0, :]

        probs = log_probs.exp()

        valid_steps = min(
            int(input_length.item()),
            int(probs.size(0)),
        )

        greedy, emission_probs = (
            self._decode_greedy(
                probs,
                valid_steps,
            )
        )

        beams = self._prefix_beam_search(
            log_probs,
            valid_steps,
        )

        top_text = (
            beams[0][0]
            if beams
            and beams[0][0].strip()
            else greedy
        )

        confidence = self._confidence(
            emission_probs,
            beams,
        )

        overlay = self._attention_overlay(
            image,
            attention2,
        )

        return {
            "text": top_text,
            "confidence": confidence,
            "beams": beams,
            "overlay": overlay,
        }

    def recognize(self, image):
        image = image.convert("RGB")
        regions = segment_handwriting_lines(
            image
        )

        results = []

        for crop, bbox in regions:
            item = self._recognize_line(crop)
            item["bbox"] = bbox
            results.append(item)

        recognized_lines = [
            r["text"].strip()
            for r in results
            if r["text"].strip()
        ]

        recognized_text = "\n".join(
            recognized_lines
        )

        page_overlay = image.copy()

        for item in results:
            x1, y1, x2, y2 = item["bbox"]

            crop = item["overlay"].resize(
                (
                    max(
                        1,
                        x2 - x1,
                    ),
                    max(
                        1,
                        y2 - y1,
                    ),
                )
            )

            page_overlay.paste(
                crop,
                (
                    x1,
                    y1,
                ),
            )

        weights = [
            max(
                len(
                    r["text"].strip()
                ),
                1,
            )
            for r in results
        ]

        confidence = (
            float(
                np.average(
                    [
                        r["confidence"]
                        for r in results
                    ],
                    weights=weights,
                )
            )
            if results
            else 0.0
        )

        # Build document-level alternatives from line-level beam alternatives.
        alternatives = []

        for line_index, item in enumerate(results):
            beams = item["beams"]

            for rank in range(
                1,
                min(
                    3,
                    len(beams),
                ),
            ):
                alt_line = beams[rank][0].strip()

                if not alt_line:
                    continue

                alt_lines = list(
                    recognized_lines
                )

                nonempty_indices = [
                    i
                    for i, result in enumerate(results)
                    if result["text"].strip()
                ]

                if line_index not in nonempty_indices:
                    continue

                target_index = (
                    nonempty_indices.index(
                        line_index
                    )
                )

                if target_index >= len(alt_lines):
                    continue

                alt_lines[target_index] = (
                    alt_line
                )

                text = "\n".join(
                    alt_lines
                )

                margin = max(
                    0.0,
                    beams[0][1]
                    - beams[rank][1],
                )

                relative = max(
                    1.0,
                    confidence
                    * math.exp(
                        -2.8 * margin
                    ),
                )

                alternatives.append(
                    (
                        text,
                        relative,
                    )
                )

        texts = [
            recognized_text
        ]

        scores = [
            confidence
        ]

        seen = {
            recognized_text
        }

        for text, score in sorted(
            alternatives,
            key=lambda x: x[1],
            reverse=True,
        ):
            if text in seen:
                continue

            seen.add(text)
            texts.append(text)
            scores.append(score)

            if len(texts) >= 3:
                break

        while len(texts) < 3:
            texts.append(
                recognized_text
            )
            scores.append(
                max(
                    1.0,
                    confidence * 0.25,
                )
            )

        remaining = max(
            0.0,
            100.0 - confidence,
        )

        alt_raw = np.array(
            scores[1:3],
            dtype=np.float64,
        )

        if alt_raw.sum() <= 0:
            alt_display = [
                remaining / 2.0,
                remaining / 2.0,
            ]
        else:
            alt_display = (
                remaining
                * alt_raw
                / alt_raw.sum()
            ).tolist()

        candidates = [
            RecognitionCandidate(
                texts[0],
                confidence,
            ),
            RecognitionCandidate(
                texts[1],
                alt_display[0],
            ),
            RecognitionCandidate(
                texts[2],
                alt_display[1],
            ),
        ]

        if confidence >= 85:
            review_status = (
                "Reviewed / High Confidence"
            )
        elif confidence >= 75:
            review_status = (
                "Medium Confidence"
            )
        else:
            review_status = (
                "Manual Review Required"
            )

        return RecognitionResult(
            recognized_text=recognized_text,
            confidence=confidence,
            review_status=review_status,
            candidates=candidates,
            preprocessed_image=clean_preview(
                image
            ),
            attention_overlay=page_overlay,
            model_name=str(
                self.checkpoint.get(
                    "model_name",
                    "ForensicAdaptiveHTRNetV3",
                )
            ),
            checkpoint_name=self.checkpoint_path.name,
        )
