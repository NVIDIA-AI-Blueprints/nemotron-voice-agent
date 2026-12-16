# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM vllm/vllm-openai:v0.34.0

RUN python3 -m pip install --no-cache-dir --no-deps \
    "dialog-dcn @ https://github.com/PolyAI-LDN/dialog-dcn-1/archive/cd7472ecd3f7bdbc7ea55737e6786fd722e4f1d7.zip" \
    scipy==1.18.1 soundfile==0.13.1 && python3 -m dialog_dcn.server --help

ENTRYPOINT []
