# MoE EP Dispatch and Combine Asynchronous Communication Example

[中文](README.md)

## Overview

This example implements the asynchronous Dispatch and Combine operators for MoE expert parallelism (EP) using PTO-ISA. Dispatch routes input tokens to expert ranks and produces routing metadata; Combine uses that metadata to return expert results to their source ranks and restore the original token order. Each operator has independent Issue and Epilogue kernels. The integrated example uses reference expert outputs between the two operators.

## Supported AI Processors

- Ascend A5 (Ascend950PR, Ascend950DT)

## Directory Layout

| Directory / File | Description |
| --- | --- |
| common/ | Operator interfaces, routing and channel mapping, tiling, window layouts and transport |
| kernel/ | Four independent Dispatch and Combine Issue and Epilogue kernels |
| host/ | Shared resource management, routing, tiling, invocation and result verification |
| scripts/ | Input preparation and output verification |
| run.sh | Build, data preparation and execution entry point |

## Operator Description

### Dispatch

#### Functionality

Let Mᵣ be the number of input tokens per rank, H the hidden dimension and K the number of routed experts. Each token, its quantization scales and routing weights are sent to the ranks owning its K experts. A token is transferred only once to a given destination rank, where output rows are expanded according to the actual expert hits.

Let R be the total number of expert hits received by the current rank and U the number of received compact tokens.

#### Specification

| Item | Data type / Shape |
| --- | --- |
| Input tokens | FP8 E4M3FN, [Mᵣ, H] |
| Input quantization scales | FP32, [Mᵣ, H/128] |
| Input TopK expert indices | INT32 (INT32 or INT64 in input files), [Mᵣ, K] |
| Input TopK weights | FP32, [Mᵣ, K] |
| Received tokens | FP8 E4M3FN, [R, H] |
| Received quantization scales | FP32, [R, H/128] |
| Received routing weights | FP32, [R] |
| Received source metadata | INT32, [R, 5]: source rank, token index, TopK index, compact slot, output row |
| Received token counts per source rank | INT32, [8] |
| Hits per local expert | INT64, [32] |
| Received rank prefix offsets | INT32, [9] |
| Local receive inverse indices | INT32, [Mᵣ, K] |
| Compact slot row mapping | INT32, slot end offsets [R] (first U entries valid), row indices [R] |
| Compact send lists per destination rank | INT32, [8, Mᵣ + 1], with the token count in the first entry of each row |

### Combine

#### Functionality

Let R be the number of expert output rows on the current rank, Mᵣ the number of input tokens on the source rank, H the hidden dimension and K the number of routed experts.

Each remote route returns one BF16 expert row and its FP32 routing weight to the source rank. The token index and TopK index determine the receive location. The source rank reads local expert results directly through the local receive inverse indices.

For each token, the source rank converts the expert results to FP32 and accumulates them in the original TopK order from index 0 to K − 1. It rounds the final sum to BF16 and restores the TopK weights to their original positions without applying them again.

#### Specification

| Item | Data type / Shape |
| --- | --- |
| Input expert results | BF16, [R, H] |
| Input received routing weights | FP32, [R] |
| Input routing metadata | INT32, [R, 5] |
| Rank prefix offsets | INT32, [9] |
| Input local receive inverse indices | INT32, [Mᵣ, K], with −1 for remote routes |
| Input TopK expert indices | INT32, [Mᵣ, K] |
| Output tokens | BF16, [Mᵣ, H] |
| Output TopK weights | FP32, [Mᵣ, K] |

## Optimization Notes

- Dispatch sends each token once per destination rank and groups the expanded output rows by expert at the receiver.
- Combine returns one expert row and its routing weight in a single asynchronous Gather write.
- Each channel submits data and the completion notification in order. Epilogue waits for incoming data and retires send completion events.

## Tiling Parameters

| Parameter | Value |
| --- | --- |
| EP ranks | 8 |
| Total / local experts | 256 / 32 |
| K | 6 |
| Token capacity M per rank (examples) | 2048, 16384 |
| Hidden dimension H | 7168 for both operators; Dispatch alone accepts positive multiples of 128 up to 8192 |
| Logical AIVs | 64, eight assigned to each rank |
| Dispatch batch size | Up to 256 deduplicated tokens |
| Combine transfer size | One expert row and its routing weight per write |

Usable shapes are additionally constrained by communication window and device memory capacity. The example input generator uses Mᵣ = max(1, M − rank).

## Overall Architecture

1. The host checks the receive counts against the TopK routes from all ranks before initializing the Dispatch communication group, window, workspace and tiling.
2. Dispatch Issue computes routing and counts, packs compact tokens and submits asynchronous transfers; Dispatch Epilogue expands received expert rows and completes outstanding communication.
3. Host constructs example BF16 expert results from Dispatch routing metadata and initializes an independent Combine communication group and window.
4. Combine Issue returns each remote expert row and its weight asynchronously. Combine Epilogue sums local and remote results in TopK order and restores the routing weights.

Both operators select routes from the same topology. If complete paths are available over both the mesh and multistage switched networks, the eight channels for each remote rank alternate between the two networks; otherwise all eight channels use the selected reachable path.

## Build and Run

Requirements: CANN supporting the target processor, PTO-ISA, CMake, a C++ compiler, MPICH, Python 3, PyTorch with FP8 support, and NumPy.

Configure CANN and MPI according to their installation instructions. From this example directory:

~~~bash
bash run.sh --build-only
~~~

Prepare data and run either example shape on eight available devices. Input data is stored in build/fixture and loaded automatically; prepare the data again when changing shapes. By default the run executes Dispatch and Combine.

### M = 16384

~~~bash
bash run.sh --prepare-data --world-size 8 --m 16384 --hidden 7168 --topk 6 --experts 256
bash run.sh --run --world-size 8 --m 16384 --hidden 7168 --topk 6 --experts 256
~~~

### M = 2048

~~~bash
bash run.sh --prepare-data --world-size 8 --m 2048 --hidden 7168 --topk 6 --experts 256
bash run.sh --run --world-size 8 --m 2048 --hidden 7168 --topk 6 --experts 256
~~~

To run Dispatch alone, prepare the corresponding shape and specify --mode dispatch:

~~~bash
bash run.sh --run --mode dispatch --world-size 8 --m 2048 --hidden 7168 --topk 6 --experts 256
~~~

| Parameter | Description |
| --- | --- |
| --mode | all (default): Dispatch and Combine; dispatch: Dispatch only |
| --world-size | EP ranks (8) |
| --m | Token capacity per rank (examples: 2048, 16384) |
| --hidden | Hidden dimension (7168 for both operators; Dispatch alone accepts positive multiples of 128 up to 8192) |
| --topk | Routed experts per token (6) |
| --experts | Total experts (256, 32 per rank) |
| --seed | Random seed for input preparation |
| --first-device | First device index |
| MPICH_ROOT, CANN_SETUP | MPI installation root; CANN setup script if not already sourced |
