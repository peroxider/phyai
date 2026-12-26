"""Batch single-case Cosmos3 requests without changing per-case random streams."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, replace

import torch

from phyai.models.cosmos3.requests_cosmos3 import Cosmos3T2VRequest, prompt_length
from phyai.models.cosmos3.requests_cosmos3_policy import Cosmos3ActionRequest

Request = Cosmos3ActionRequest | Cosmos3T2VRequest


class Cosmos3BatchAdapter:
    def key(self, request: Request) -> tuple | None:
        if not isinstance(request, (Cosmos3ActionRequest, Cosmos3T2VRequest)):
            return None
        if isinstance(request, Cosmos3ActionRequest) and (
            request.command is not None or not request.record_receipt
        ):
            # Commands run independently. Splitting also requires row receipts.
            return None
        plan = request.noise_plan
        if plan is None or len(plan.case_ids) != 1:
            # Legacy RandomState depends on the complete batch shape.
            return None
        if isinstance(request, Cosmos3T2VRequest) and request.noise is not None:
            return None
        key = [
            type(request),
            plan.weights_version,
            plan.transform_version,
            plan.runtime_version,
        ]
        for field in fields(request):
            value = getattr(request, field.name)
            if field.name == "noise_plan":
                continue
            if isinstance(value, torch.Tensor):
                if value.ndim == 0 or value.shape[0] != 1 or value.device.type != "cpu":
                    return None
                key.append((value.shape, value.dtype))
                if field.name in ("text_mask", "neg_text_mask"):
                    try:
                        key.append(prompt_length(value))
                    except ValueError:
                        # Validate a malformed prompt outside the shared batch.
                        return None
            else:
                # In particular, False and 0.0 must not match weight version 0.
                key.append((type(value), value))
        return tuple(key)

    def merge(self, requests: list[Request]) -> Request:
        first = requests[0]
        ids = tuple(req.noise_plan.case_ids[0] for req in requests)
        tensors = {
            field.name: torch.cat([getattr(r, field.name) for r in requests], dim=0)
            for field in fields(first)
            if isinstance(getattr(first, field.name), torch.Tensor)
        }
        return replace(
            first, noise_plan=replace(first.noise_plan, case_ids=ids), **tensors
        )

    def split(self, result: dict, count: int) -> list[dict]:
        def row(value, index):
            if isinstance(value, torch.Tensor):
                if not value.ndim or value.shape[0] != count:
                    raise ValueError("Unexpected Cosmos3 output batch size")
                return value[index : index + 1].clone()
            if isinstance(value, dict):
                return {k: row(v, index) for k, v in value.items()}
            return value

        receipt = result["receipt"]
        ids = receipt["case_ids"]
        streams = receipt["noise"]["streams"]
        if len(ids) != count or any(
            len(s["sha256"]) != count for s in streams.values()
        ):
            raise ValueError("Unexpected Cosmos3 receipt count")
        # Slice before copying so a long Flow SDE trace does not copy every
        # other row's fingerprints once per output.
        outputs = []
        for i in range(count):
            item = {k: row(v, i) for k, v in result.items() if k != "receipt"}
            noise = dict(receipt["noise"])
            noise["streams"] = {
                name: dict(stream, sha256=[stream["sha256"][i]])
                for name, stream in streams.items()
            }
            item["receipt"] = deepcopy(dict(receipt, case_ids=[ids[i]], noise=noise))
            outputs.append(item)
        return outputs
