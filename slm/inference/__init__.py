# Copyright 2026 Sumanth Mandavalli
# SPDX-License-Identifier: Apache-2.0

"""Ask the trained models questions. See `python -m slm.inference --help`."""

from slm.inference.gpt import PortLogisticsGPT
from slm.inference.lora import PortLogisticsQwen

__all__ = ["PortLogisticsGPT", "PortLogisticsQwen"]
