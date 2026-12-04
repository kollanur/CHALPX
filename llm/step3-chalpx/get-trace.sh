#!/usr/bin/env bash
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# Downloads the Azure LLM inference trace (conversation, 2023; Patel et al., "Splitwise", ISCA 2024)
# from github.com/Azure/AzurePublicDataset, used for the llama-server neighbour's arrival times.
set -eu
D=${TRACE_DIR:-/work/$USER/llm-traces}; mkdir -p "$D"
URL=https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv
if [ -s "$D/azure_conv.csv" ]; then echo "have $D/azure_conv.csv"; exit 0; fi
curl -fL "$URL" -o "$D/azure_conv.csv" && head -2 "$D/azure_conv.csv" && wc -l "$D/azure_conv.csv"
