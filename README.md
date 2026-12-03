# Communication roofline of 3D parallelism

Big AI models are trained on many GPUs at once. The GPUs must keep sending each other data, and that takes time. This experiment uses simple formulas and small simulations to ask one question: if a training job grows from 8 GPUs to 16, how much faster does it get? The answer depends on how the work is split. One split is only 1.07x faster. Another is 2.00x faster. Nothing here was measured on real GPUs. Every number comes from a model that runs on an ordinary CPU.

## What the code does

1. Describes how long it takes to send data over a fast link and a slow link.
2. Simulates how a ring of GPUs adds up its data, and counts the bytes each GPU sends.
3. Compares how much math each way of splitting a model does for every byte it sends.
4. Simulates the idle time when a model is split into stages, like an assembly line.
5. Predicts the time of one training step for four setups with 8 or 16 GPUs.

## Blog post

[Why Adding More GPUs Can Make Training Slower: The Communication Roofline of 3D Parallelism](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/communication-roofline-3d-parallelism/)

## Words used here

| Word | Meaning |
|---|---|
| Node | One server. Here it holds 8 NVIDIA H100 GPUs. |
| NVLink | The fast link between GPUs inside a node. |
| InfiniBand | The slower network between nodes. |
| NIC | The network card that connects a node to InfiniBand. This model has one per GPU, so 8 per node. |
| Bandwidth | How many bytes a link carries per second. |
| Latency (alpha) | The fixed delay before a message starts to arrive. |
| FLOP | One math operation on decimal numbers. |
| Tensor parallelism (TP) | Splits every layer across GPUs. The GPUs must talk inside every layer. |
| Pipeline parallelism (PP) | Gives each GPU (or group of GPUs) a block of layers, like an assembly line. |
| Data parallelism (DP) | Gives each copy of the model a different part of the batch. DDP is a common version. |
| FSDP | Data parallelism where each GPU stores only a piece of the model. |
| All-reduce | Every GPU adds its numbers to everyone else's, and all get the total. |
| Reduce-scatter (RS), all-gather (AG) | The two halves of an all-reduce: add up the pieces, then share them. |
| Micro-batch | A small part of the batch. |
| Bubble | The share of time GPUs sit idle in a pipeline. |
| GPipe, 1F1B, interleaved | Three orders for running the forward and backward passes in a pipeline. |
| MFU | The share of the GPUs' top speed that goes into useful math. |
| Roofline | A chart of the best speed you can reach for a given amount of math per byte sent. |
| `h`, `L` | Model width (8192) and number of layers (80). |
| `t`, `p`, `d` | Number of GPUs or groups used for TP, PP and DP. |
| `m`, `v` | Micro-batches per step, and blocks of layers per GPU in the interleaved order. |

## How it works

![Two servers with 8 GPUs each, joined by a slow link, with three ways to use the second server](results/cluster-grid.png)

*This is a drawing, not measured data. Each large box is one node. Green marks NVLink inside a node, and the red line marks the slower InfiniBand between nodes. The purple, orange and blue shapes are three ways to use the second node. For simplicity, the PP and DP arrows show only one pair of GPUs.*

## What each part of the code does

### Part 1: setup

Loads the libraries and sets the speed and delay of each link.

**Result:** per GPU, InfiniBand is 9x slower than NVLink. A ring of GPUs that spans two nodes keeps 89% of NVLink's bandwidth, because only one hop in eight uses the slow link. That is the best case, with the 8 NICs sharing the work evenly.

### Part 2: how long a message takes

Uses a simple rule: time = fixed delay + size divided by bandwidth.

![Effective bandwidth against message size for NVLink and InfiniBand](results/effective_bandwidth_vs_message_size.png)

*These lines come from the formula. The horizontal axis is message size and the vertical axis is the speed the message really gets, and both use a log scale. Green is NVLink and red is InfiniBand. Small messages are slow because of the fixed delay. The dashed lines are full speed, the dotted lines mark half speed, and the black line is one tensor-parallel message.*

**Result:** a 67.1 MB message moves at 441.1 GB/s on NVLink and 49.7 GB/s on InfiniBand, close to each link's full speed.

### Part 3: adding up data around a ring

Simulates a ring of GPUs with small arrays and checks that every GPU ends with the right total.

![Animation of an 8-GPU ring all-reduce](results/ring-allreduce.gif)

*This is an illustration. Eight GPUs sit in a circle, and each bar is one GPU's data cut into 8 pieces. Colored squares are pieces moving to the next GPU. Brighter pieces have more of the sum added in. The first 7 steps add the pieces up and the next 7 steps share the finished pieces.*

**Result:** all the sums were correct. These are the bytes each GPU sends, as a multiple of its data size M.

| GPUs | Reduce-scatter | All-gather | All-reduce |
|---|---|---|---|
| 2 | 0.5000 | 0.5000 | 1.0000 |
| 4 | 0.7500 | 0.7500 | 1.5000 |
| 8 | 0.8750 | 0.8750 | 1.7500 |
| 16 | 0.9375 | 0.9375 | 1.8750 |

### Part 4: math done per byte sent

Works out how many FLOPs each way of splitting does for every byte it sends. The "needed" column is the number at which computing and sending take equally long.

![Diagram of tensor parallelism in one MLP block](results/tp-mlp.png)

*This is a diagram of tensor parallelism. Every GPU gets the same input X but holds a different slice of the weights, so each makes a partial answer. The red all-reduce adds the partial answers. The next layer must wait for that sum, so this sending can't hide behind other work.*

| Split | FLOPs per byte | Needed | Link |
|---|---|---|---|
| TP, t = 8, inside a node | 5,266 | 2,198 | NVLink |
| TP, t = 16, two nodes | 2,458 | 2,472 | ring across nodes |
| PP, p = 8 | 1,474,560 | 19,780 | InfiniBand |
| DDP, d = 16, 8k tokens per GPU | 13,107 | 19,780 | InfiniBand |
| DDP, d = 16, 32k tokens per GPU | 52,429 | 19,780 | InfiniBand |
| FSDP, d = 16, 8k tokens per GPU | 8,738 | 19,780 | InfiniBand |
| FSDP, d = 16, 32k tokens per GPU | 34,953 | 19,780 | InfiniBand |

**Result:** DP and FSDP pass once each GPU handles enough tokens (12,362 for DDP and 18,544 for FSDP). TP is modelled as never sending while it computes, so its sending time adds on top. That caps it at 71% of top speed for t = 8 and 50% for t = 16.

### Part 5: the roofline chart

Draws those numbers on one chart.

![Roofline chart with NVLink and InfiniBand limits](results/communication_roofline_nvlink_vs_infiniband.png)

*These points come from the formulas. The horizontal axis is math per byte sent and the vertical axis is the speed one GPU can reach, and both use a log scale. Green is the NVLink limit and red is the InfiniBand limit. The dashed purple curve is for TP, which can't send and compute at the same time. Purple dots are TP, blue dots are FSDP, and the orange dot is PP. Moving right is better.*

![Animation of the TP and FSDP points moving on the roofline](results/roofline-point.gif)

*This animation is drawn from the same formulas. The blue dot is FSDP, and it climbs as each GPU gets more tokens. The purple dot is TP, and it slides down the dashed curve as more GPUs share each layer. The corner text shows each one's share of top speed. It treats FSDP's math per byte as equal to its tokens per GPU, so its FSDP numbers differ a little from the table below.*

| Point | Share of top speed |
|---|---|
| TP, t = 4 | 84.8% |
| TP, t = 8 | 70.6% |
| TP, t = 16 | 49.8% |
| TP, t = 32 | 32.5% |
| FSDP, 4k tokens per GPU | 22.1% |
| FSDP, 8k tokens per GPU | 44.2% |
| FSDP, 32k tokens per GPU | 100.0% |
| PP, p = 8 | 100.0% |

**Result:** TP keeps losing speed as it spreads over more GPUs. FSDP recovers when each GPU gets more tokens. The PP number leaves out idle time, which parts 6 to 9 cover.

### Part 6: pipeline orders

Writes out the order of work for GPipe, 1F1B and interleaved, with 4 stages and 8 micro-batches. F3 means the forward pass of micro-batch 3, and B3 means its backward pass.

**Result:** on the first GPU, GPipe runs all 8 forward passes first. 1F1B runs 4, then switches between backward and forward passes.

### Part 7: pipeline simulator

Plays those orders out and measures the idle time.

| Order | Total time | Bubble in simulation | Bubble from formula | Most micro-batches stored at once |
|---|---|---|---|---|
| GPipe | 33.0 | 0.273 | 0.273 | 8.0 |
| 1F1B | 33.0 | 0.273 | 0.273 | 4.0 |
| Interleaved, v = 2 | 28.5 | 0.158 | 0.158 | 5.5 |

**Result:** 1F1B is as slow as GPipe, but it stores half as much. Only the interleaved order cuts the idle time. Time is in units of one forward pass through a stage.

### Part 8: timeline of each order

Draws the three timelines.

![Timelines for GPipe, 1F1B and interleaved](results/pipeline_schedules_gpipe_1f1b_interleaved.png)

*This comes from the simulator. Each row is a GPU and time runs left to right. Blue is a forward pass, orange is a backward pass, and the number is the micro-batch. In the bottom panel, dark and light shades are the GPU's two blocks of layers. White gaps are idle time.*

![Animation of the 1F1B and interleaved timelines filling in](results/pipeline-bubble.gif)

*This animation uses the same timings. Grey areas are idle time. It plays 1F1B first (v = 1) and then the interleaved order (v = 2). The counter shows the idle share of the time played so far, so it only settles when a timeline is full.*

**Result:** GPipe and 1F1B have the same total idle time. The interleaved timeline is shorter.

### Part 9: idle time against number of micro-batches

Repeats the simulation for 4 to 64 micro-batches.

![Idle share against number of micro-batches](results/pipeline_bubble_vs_micro_batches.png)

*The horizontal axis is the number of micro-batches and the vertical axis is the idle share. Lines are the formulas and markers are the simulator. Blue is GPipe and 1F1B, and orange is interleaved. The markers sit on the lines.*

**Result:** with 8 micro-batches the bubble is 0.273 (0.158 interleaved). With 64 it is 0.045 (0.023 interleaved).

### Part 10: going from 8 to 16 GPUs

Predicts the time for one training step of a model with 64.4 billion parameters, using 262,144 tokens.

![Step time split into compute and waiting for four setups](results/step_time_8_vs_16_gpus.png)

*This comes from the model. Each bar is one training step and shorter is better. Blue is computing and red is waiting for tensor-parallel messages. The small orange and brown parts are pipeline idle time and sending. The top bar uses 8 GPUs and the other three use 16.*

| Setup | Step time (s) | Speedup | MFU |
|---|---|---|---|
| TP = 8, one node | 19.01 | 1.00x | 67% |
| TP = 16, two nodes | 17.76 | 1.07x | 36% |
| TP = 8 and DP = 2 | 9.51 | 2.00x | 67% |
| TP = 8 and PP = 2 | 9.74 | 1.95x | 66% |

**Result:** stretching TP across two nodes gains almost nothing. Its waiting time is 6.44 s of moving bytes plus 4.92 s of delays. If each node had only one NIC, the same setup would take 62.86 s, or 0.30x the speed of one node.

![Flowchart for choosing where each kind of parallelism goes](results/placement-rule.png)

*This flowchart sums up the rule from the post. Start at the top and answer each question. Purple is TP, which stays inside a node. Orange is PP, which goes across nodes. Blue is DP or FSDP, which goes on the outside. HSDP is a mix of FSDP inside a node and DP across nodes.*

## Limits

- Nothing was measured on real GPUs. Real runs lose time in ways this model skips.
- The delays (3 and 8 microseconds) are rough guesses. They make up almost half of the waiting time for TP = 16, so read 1.07x as "about no gain".
- The two-node ring assumes the best case, where all 8 NICs share the work evenly.
- Memory is left out. The post estimates that training a model this size needs about 1 TB, but one node has 640 GB. So the 8-GPU setup could not run as described.
- Only one kind of GPU and network is modelled, and the attention cost that grows with longer text is ignored.

## Files

| Path | What it is |
|---|---|
| `communication_roofline_3d_parallelism.py` | All the code, in 10 parts |
| `communication_roofline_3d_parallelism.ipynb` | The same code as a notebook, with its saved results |
| `results/communication_roofline_3d_parallelism_outputs.txt` | The printed output of each part |
| `results/` | Plots, diagrams and animations |
| `animations/` | Source files for the animations and diagrams |
| `requirements.txt` | Package versions |

## Run it

Needs Python 3.11. The notebook took about 20 seconds in one run on the CPU of a Windows PC.

```bash
pip install -r requirements.txt
jupyter notebook communication_roofline_3d_parallelism.ipynb
```

The `.py` file holds the same code with `# %%` markers, so VS Code can run it part by part. It has a `%pip` line at the top, so plain `python` can't run it.

To redraw an animation (needs LaTeX):

```bash
manim render -qm animations/ring_allreduce.py RingAllreduce
manim render -qm animations/roofline_point.py RooflinePoint
manim render -qm animations/pipeline_bubble.py PipelineBubble
```
