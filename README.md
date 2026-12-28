# Khemkapital Agent

**Two language models, one local inference engine and an integrated agent harness. Tested on a laptop GPU with 4 GB of VRAM.**

Khemkapital Agent runs Ministral 3B and Jet-Nemotron 4B locally. It loads the models, manages GPU memory, routes work between them, runs tools and checks the results. It can fill both the inference role of Ollama and the orchestration role of an agent harness such as Hermes Agent or OpenClaw. Neither a separate model server nor an external agent framework is required.

On an NVIDIA GeForce RTX 2050, the two models alternated between independent CUDA graphs. The system passed **44 platform tests** and completed **eight guided scientific programming tasks** with **16 generated tests** and independent numerical checks.

[Quick start](#quick-start) · [Architecture](#architecture) · [Benchmark results](#benchmark-results) · [Evidence](#evidence)

## Why context allocation matters on a small GPU

Model weights, activations and attention caches compete for the same memory. [Ollama recommends at least 64,000 tokens](https://docs.ollama.com/context-length) for context-intensive workloads such as coding and agents. That recommendation illustrates the memory challenge for a laptop.

At the configured Ministral KV rate of 104 KiB per token, reserving a full 65,536-token cache would require **6,656 MiB for the cache alone**.

| Context length | Estimated Ministral KV storage |
|---:|---:|
| 1,024 tokens | 104 MiB |
| 4,096 tokens | 416 MiB |
| 8,192 tokens | 832 MiB |
| 16,384 tokens | 1,664 MiB |
| 32,768 tokens | 3,328 MiB |
| 65,536 tokens | 6,656 MiB |

Khemkapital Agent starts with a smaller allocation, reuses previously computed prefixes and grows the cache as the sequence expands. It can start a task without reserving a 64K window. Usable context depends on the model, its cache layout and available memory.

The same principle applies to agent instructions. File operations, numerical checks, tool validation, error tracking and evidence management run in the application. The model receives the relevant instructions, tool schemas and observations for the current step. The runtime can perform these operations without inserting a full skill manual into every prompt.

## Quick start

Use Python 3.10 or later. The measured GPU configuration used Python 3.12.10, PyTorch 2.12.0+cu126, CUDA 12.6, Transformers 5.14.1 and bitsandbytes 0.49.2 with Accelerate 1.14.0 on Windows.

### 1. Prepare the models

**The two checkpoints are included through Git LFS.** Install Git LFS before cloning. The full checkout downloads about 19.4 GB of LFS objects. The default model paths in [roles.json](roles.json) are relative to the repository root.

```bash
git lfs install
git clone https://github.com/karimkhemkapital/khemkapital-agent.git
cd khemkapital-agent
git lfs pull
```

```text
models/
├── ministral-3-3b-instruct-bf16-repaired/
└── jet-nemotron-4b/
```

The Ministral directory refers to the repaired checkpoint used by this configuration. If the files live elsewhere, update each role’s `model_path` before starting.

Run the commands from the repository root. Install a CUDA-enabled PyTorch build compatible with your GPU and driver, then install the project and its NF4 dependencies.

```bash
python -m pip install -e ".[nf4,safetensors]"
python cli.py probe
```

The optional `cuda_sparse` and `data` extras provide CuPy kernels and spreadsheet support. The desktop interface uses Tkinter.

### 2. Prepare the runtime

To use the same NF4 weights as the reference PC, run this once after cloning. It checks both model configurations, the ten Safetensors shards and the two NF4 weight files against [the release manifest](release_nf4.json). It installs local copies using paths specific to your machine. Allow about 3.8 GB of additional disk space.

```bash
python install_nf4.py
```

If you move the checkout, run the installer again. It leaves existing caches intact. The two membrane adapters are already included. To train new adapters, use `python cli.py align-membrane --roles roles.json --nf4 --d-z 128 --steps 200` in a separate checkout.

For a fresh quantization experiment, use `python cli.py prequant --roles roles.json --dtype float16` in a separate checkout. Recalibration can change output tokens. Skip this step when reproducing the reference setup.

### 3. Choose an interface

Launch the native desktop application.

```bash
python cli.py ui --roles roles.json --nf4 --enable-tools --offline
```

Run a multi-model task from the command line.

```bash
python cli.py agent --roles roles.json --nf4 --multi-role --enable-tools --offline --workspace . --goal "Create a Python module for matrix multiplication, write unit tests and run them."
```

Start the local HTTP API.

```bash
python cli.py serve --roles roles.json --nf4 --host 127.0.0.1 --port 11435 --offline
```

The installed `khemkapital-agent` command accepts the same subcommands as `python cli.py`. The `--offline` flag disables web search and extraction. File and terminal tools operate with the permissions of the local process. The workspace specifies the starting directory and does not provide filesystem isolation.

## Architecture

The runtime connects inference, tool execution, verification and persistent memory in one process. The diagram shows the functional data flow. Bidirectional arrows represent information exchanged across steps.

```mermaid
flowchart TB
    User["User"] --> UI["Desktop · CLI · HTTP API"]
    UI --> Agent

    subgraph Orchestration
        Agent["FractalAgent"] <--> Context["TurnContext · active mission"]
        Agent <--> Plan["Planning and decomposition"]
        Agent <--> Router["FractalRouter"]
        Agent <--> Council["Council · peer review"]
        Context <--> Transcript["PrefixStableTranscript"]
    end

    subgraph Inference["Inference and memory management"]
        Engine["RoleEngine"] <--> Weights["SharedWeights · NF4"]
        Engine <--> Residency["ResidencyManager"]
        Residency <--> Budget["MemoryBudget · VRAM and RAM"]
        Budget --> Allocation["AllocationPlan"]
        Allocation --> Engine
    end

    subgraph Neurons["Neuron allocation"]
        NR["NeuronAttentionRouter"] --> Clusters["Cluster scores · Top-K · Top-Mass"]
        Clusters --> Map["NeuronAttributionMap"]
        Store["NeuronStore · protected neurons"] <--> Map
        Map --> NC["NeuronAttentionController"]
        NC --> Kernels["Masks · sparse NF4 kernels"]
    end

    subgraph GPU["Per-model execution"]
        G1["SafeResidentDecode · CUDA graph 1"] <--> KV1["Ministral KV cache"]
        G2["JetDecode · CUDA graph 2"] <--> KV2["Hybrid KV and recurrent state"]
        G1 <--> M1["Ministral 3B"]
        G2 <--> M2["Jet-Nemotron 4B"]
    end

    subgraph Shared["Shared probabilistic state"]
        Mem["ZurekPointerMembrane"] <--> Drafts["Private drafts"]
        Mem <--> Pointers["Shared states · confidence · variance"]
        Mem <--> Fusion["Gaussian fusion · KL divergence"]
        Mem <--> Latent["Optional latent adapters"]
        Mem <--> Janus["Janus retrieval · F+ · F− · Σ"]
    end

    subgraph Execution["Native tools and validation"]
        DFA["JSON DFA · argument validation"] --> Tools["ToolRegistry"]
        Tools --> Actions["Files · terminal · math · data · web"]
        Tools <--> Guard["SecurityGuard · checkpoints · undo"]
        Actions --> Gates["Quality gates · tests · numerical checks"]
        Gates <--> Evidence["EvidenceLedger"]
    end

    subgraph Correction["Introspection and feedback"]
        Intro["IntrospectionController"] <--> Causal["Causal graph · attempt history"]
        Intro <--> Loops["Loop detection · failure analysis"]
        Intro --> Replan["Reversal and replanning"]
        Intro <--> Feedback["Feedback · R+ · R− · Σ"]
    end

    subgraph Persistence["Local persistence"]
        DB["SQLite · sessions · lessons · events"]
        Vault["Obsidian vault · notes and links"]
        Chain["CodeChain · SHA-256 linked blocks"]
        Chain --> Ledger["Blueprints · file hashes · test evidence"]
        Ledger --> Vault
    end

    Router <--> Engine
    Council <--> Engine
    Transcript --> Engine
    Allocation --> NC
    Residency <--> NR
    Engine <--> NC
    Kernels --> G1
    Kernels --> G2
    Engine <--> G1
    Engine <--> G2
    M1 <--> Mem
    M2 <--> Mem
    Mem <--> Council
    Mem <--> Context
    Mem --> NR
    Mem <--> Residency
    Agent <--> DFA
    Agent <--> Intro
    Tools <--> Intro
    Gates --> Intro
    Replan --> Plan
    Feedback <--> Mem
    Feedback <--> Engine
    Feedback <--> Context
    Feedback --> Chain
    Feedback --> DB
    Feedback --> Vault
    Intro <--> DB
    Intro <--> Mem
    Janus <--> Vault
    Evidence --> Chain
    Tools <--> Chain
    Gates --> Result["Answer and supporting evidence"]
    Result --> User
```

## Two general-purpose models

The router assigns work by task and execution state. Both models can contribute to reasoning, code, analysis and review. The benchmark used Ministral for generation and Jet-Nemotron for a separate review of the numerical evidence.

| Setting | LLM_1 | LLM_2 |
|---|---|---|
| Model | Ministral-3-3B-Instruct-2512-BF16 | Jet-Nemotron-4B |
| Nominal parameters | 3 billion | 4 billion |
| Attention | Full | Hybrid |
| Native context | 262,144 tokens | 32,768 tokens |
| Nominal KV rate | 104 KiB/token | 10 KiB/token |
| Residency policy | Always resident | Hot swap with offload |
| Base active fraction | 95% | 60% |
| Configured FFN retention | 100% | 72% |
| Benchmark precision | NF4 weights, FP16 compute | NF4 weights, FP16 compute |

At 16 bits per parameter, seven billion parameters would occupy roughly 14 GB before caches and activations. The runtime combines quantization, tied embeddings, calibrated feed-forward layers, adaptive cache capacity and offloading to fit the workload to available hardware.

### CUDA graphs and KV caches

[RoleEngine](core/engine.py) manages model handles and chooses the decoding path. [ResidentDecode](core/graph_decode.py) and [JetDecode](core/jet_decode.py) maintain separate CUDA graphs. JetDecode also manages the recurrent and convolution states used by Jet-Nemotron. [TextHarness](core/khemkapital_agent.py) exposes single-sequence generation.

```mermaid
flowchart LR
    Prompt["Incoming prompt"] --> Prefix["Find reusable prefix"]
    Prefix --> Need["Calculate required capacity"]
    Need --> Fits{"Cache fits?"}
    Fits -->|Yes| Replay["Replay CUDA graph"]
    Fits -->|No| Grow["Grow cache and recapture"]
    Grow --> Replay
    Replay --> Generate["Generate tokens"]
    Generate --> Save["Retain reusable state"]
    Save --> Prefix
```

### Adaptive neuron allocation

The [neuron router and controller](core/neuron_attention.py) use activations, weight statistics, cluster scores, resident masks, protected neurons and uncertainty to select a working set for each model. Hysteresis reduces unnecessary changes in allocation.

The runtime supports Top-K and Top-Mass selection, CATS activation thresholds, TEAL magnitude filtering, cache-aware selection, sparse GEMV, Split-K and NF4 embedding lookup. The [surgery tools](surgery/surgery.py) handle calibration and neuron layout. The [neuron store](surgery/neuron_store.py) manages stored slices.

A smaller active set affects actual computation according to the selected execution path. The benchmark records active and resident neurons separately from the executed FLOP ratio.

## Shared probabilistic memory

[ZurekPointerMembrane](core/membrane.py) separates each model’s private drafts from shared proposals. A proposal records its source, content, variance, stability, verification status, links and conflicts. The membrane uses Gaussian fusion, logit entropy and KL divergence to track how proposals evolve.

When evidence supports a proposal, the runtime can promote it to shared memory. When proposals conflict, the council or an external verifier can reassess them. The optional latent bridge uses calibrated adapters to exchange representations across models with different hidden dimensions. The base model weights remain unchanged.

### R+, R− and Σ

[Feedback](core/feedback.py) connects observed outcomes to the active mission, model, memory and resource manager.

| Signal | Interpretation | Contribution to role uncertainty |
|---|---|---:|
| R+ | A verified claim or successful operation with supporting evidence | 0.05 |
| R− | A recorded failure, invalid result or unsuccessful strategy | 1.00 |
| Σ | A contradiction or unresolved claim | 0.75 |

The membrane averages the applicable signals with a baseline derived from shared and private proposal variance. The controller can then adjust the active neuron budget. An R− record can also carry a rule for avoiding the same failure on a later attempt. This feedback operates at inference time without fine-tuning either base model.

### Introspection 180°

The [introspection controller](core/introspection.py) tracks the active contract, tool calls, observations, attempts and unresolved obligations. Its causal graph groups failures into seven categories: perception, interpretation, logic, communication, strategy, execution and validation.

```mermaid
flowchart TD
    Goal["Mission and acceptance criteria"] --> Plan["Plan"]
    Plan --> Act["Generate or execute"]
    Act --> Observe["Inspect outputs and evidence"]
    Observe --> Check{"Outcome"}
    Check -->|Verified| Positive["R+ · retain evidence"]
    Check -->|Failed| Negative["R− · record cause and avoidance rule"]
    Check -->|Conflicting| Conflict["Σ · compare proposals"]
    Negative --> Diagnose["Reconstruct situation and detect repetition"]
    Conflict --> Diagnose
    Diagnose --> Revise["Change strategy and update allocation"]
    Revise --> Plan
    Positive --> Contract{"All obligations met?"}
    Contract -->|No| Plan
    Contract -->|Yes| Finish["Finalize and persist"]
```

A verified correction can deactivate an error while preserving its history. The controller operates on observable actions, outputs and evidence.

### Obsidian, SQLite and Janus retrieval

SQLite stores session state, events, tool calls and lessons. The Obsidian-compatible Markdown vault stores goals, evidence, errors, conflicts, source references and linked notes. Janus retrieval combines local embeddings, character n-grams, cosine similarity, metadata and links across three sectors.

- **F+** contains positive proposals and verified knowledge.
- **F−** contains errors and invalidated proposals that can guide avoidance.
- **Σ** holds conflicts awaiting resolution.

Retrieval brings relevant evidence into the working context without replaying the entire session history.

### CodeChain and evidence integrity

[CodeChain](core/code_chain.py) is a local, append-only chain of SHA-256-linked records. It tracks blueprints, amendments, source mappings, implementations, test results and feedback events. Each block references its predecessor. A separate head records the expected chain state.

Verification binds test evidence to specific file contents. A changed file can invalidate earlier evidence. The chain covers recorded events and artifacts and requires no mining, external network or distributed consensus.

## Native tools and quality checks

| Capability | Implementation |
|---|---|
| Planning, routing and peer review | [FractalAgent](agent/agent.py), [FractalRouter](agent/router.py), [Council](core/council.py) |
| Scientific code generation and repair | [ProjectTurn](agent/project.py), [arithmetic repair](agent/repair.py) |
| Context and allocation | [TurnContext](core/turn_state.py), [memory budgets](core/runtime.py), [allocation algorithms](core/alloc.py) |
| Quantized execution | [SharedWeights](core/shared_weights.py), [sparse NF4 kernels](core/sparse_nf4_cuda.py) |
| Structured tool calls | [JSON state machine, schema and argument validation](core/constrained_json.py) |
| File operations, terminal, math and optional web tools | [Tool registration](cli.py) |
| Tabular analysis | [Data tools](core/data_tools.py) |
| Syntax, test evidence, file changes and blueprint completion | [Quality gates](core/quality_gates.py) |
| Untrusted content, checkpoints, undo and evidence tracking | [Safeguards](core/safeguards.py) |
| Desktop and HTTP interfaces | [Desktop](ui/desktop.py), [server](api/server.py) |

## Project structure

```text
Khemkapital-Agent/
├── agent/               Agent loop, routing, project assembly and repairs
├── core/                Inference, CUDA graphs, memory, feedback and verification
├── introspection_180/   Causal analysis, contracts, state machine and replanning
├── surgery/             Neuron profiling, layout and storage
├── api/                 Local HTTP server
├── ui/                  Native desktop application
├── skills/              Reference material for integrated capabilities
├── models/              Checkpoints distributed via Git LFS
├── vault/               Local Markdown memory and CodeChain journal
├── test/                Published benchmark evidence
├── roles.json           Model paths, memory policies and neuron budgets
├── cli.py               Command-line entry point
└── pyproject.toml       Package metadata and dependencies
```

## Benchmark results

The published campaign ran on Windows with an NVIDIA GeForce RTX 2050, 4 GB of VRAM and driver 621.47. The measurements come from revision `27007c6c1565`, before the Khemkapital Agent rename. The original evidence retains the identifiers used during that run.

| Check | Recorded result |
|---|---:|
| Platform tests | **44/44 passed, 0 skipped** |
| Guided scientific programming tasks | **8/8 completed** |
| Generated numerical tests | **16/16 passed** |
| Introspection contracts | 8/8 complete |
| File hashes matched to verification records | 16/16 |
| Local chains checked | 8/8 |
| Linked blocks checked | 142 |
| Architecture references checked statically | 286 |

The static check matched architecture entries to code symbols. It did not exercise all 286 entries simultaneously.

### Two models on a 4 GB GPU

The GPU test alternated Jet-Nemotron → Ministral → Jet-Nemotron → Ministral. Both model handles remained loaded after initialization. Each model reused a distinct CUDA graph and reproduced its token IDs on the second deterministic call. The test also checked KV growth, agreement with TextHarness and release of generation resources. It measured alternating execution, not simultaneous decoding.

| Memory measurement | MiB |
|---|---:|
| Physical VRAM | 4,096 |
| Peak PyTorch allocation during platform tests | 2,898.18 |
| Peak PyTorch reservation during platform tests | 3,048 |
| Peak PyTorch reservation during the eight tasks | 3,130 |
| Highest device-wide sample after a platform call | 3,969.90 |

After a verified proposal, Jet-Nemotron used **239,076 of 283,392 resident neurons** (84.36%). An injected numerical error increased its active budget while Ministral retained its graph. The recorded execution path reported a FLOP ratio of 1.0. The active fraction alone does not establish a reduction in energy use.

### Four new projects and four repairs

The first four tasks started without a source module. The last four started with faulty implementations. Each task used detailed numerical instructions and a function-level plan. Ministral generated code and tests. Jet-Nemotron reviewed the measurements using a constrained PASS/FAIL response. All eight reviews returned PASS.

The harness assembled functions, combined two additional QR proposals and tested targeted sign changes for Boris and the double pendulum. The external numerical checker also guided candidate selection on those two repairs.

| Task | Measured quantity | Result | Acceptance criterion |
|---|---|---:|---:|
| Crank–Nicolson heat solver | Maximum error across three grids | 1.225 × 10⁻⁴ | < 10⁻³ |
| Velocity-Verlet Kepler orbit | Peak relative energy drift | 8.527 × 10⁻⁶ | < 10⁻³ |
| Householder QR | Maximum eigenvalue error | 4.619 × 10⁻¹⁴ | < 10⁻⁷ |
| 1D Schrödinger solver | Ground-state energy at N = 40 | 0.4973 | 0.5 ± 0.02 |
| Van der Pol RK4 repair | Error after one period | 3.188 × 10⁻⁹ | < 10⁻⁶ |
| Boris integrator repair | Peak squared-speed error | 1.998 × 10⁻¹⁵ | < 10⁻¹⁰ |
| Cooley–Tukey FFT repair | Maximum difference from complex DFT | 6.758 × 10⁻¹³ | < 10⁻⁹ |
| Double pendulum repair | Peak energy drift | 1.215 × 10⁻⁶ | < 10⁻⁴ |

### Execution time and token usage

| Task | Input tokens | Output tokens | Total tokens | Elapsed time |
|---|---:|---:|---:|---:|
| Crank–Nicolson | 836 | 572 | 1,408 | 60.56 s |
| Kepler | 794 | 381 | 1,175 | 17.57 s |
| QR | 1,349 | 1,171 | 2,520 | 40.02 s |
| Schrödinger | 913 | 557 | 1,470 | 20.93 s |
| Van der Pol | 1,198 | 640 | 1,838 | 28.65 s |
| Boris | 809 | 492 | 1,301 | 23.33 s |
| FFT | 960 | 564 | 1,524 | 24.88 s |
| Double pendulum | 590 | 323 | 913 | 16.74 s |
| **Total** | **7,449** | **4,700** | **12,149** | **232.68 s** |

The eight tasks took **3 minutes 52.68 seconds**. Model calls accounted for 213.00 seconds, or **22.07 output tokens/s** including prompt processing. End-to-end throughput was **20.20 output tokens/s** including tools, file operations, validation and finalization. The first call to each model includes on-demand loading. Shared process initialization is excluded.

The runtime recorded 34 CUDA graph generations and 4,658 replayed tokens. Jet’s eight constrained reviews ran outside the graph. Across the platform suite and the eight tasks, 52 instrumented calls accounted for 7,780 input and 4,744 output tokens, **12,524 tokens in total**. Two direct TextHarness comparisons were outside this counter. Cache reuse and graph replays are not added again.

### Introspection and feedback evidence

The final campaign recorded 42 introspection iterations, 74 pre-tool events, 74 observations and eight final answers. All eight contracts recorded inspection, assertions and tests. No checklist items remained open.

The eight final chains contain **86 R+ events, 0 R− events and 0 Σ events**. The positive events include 42 runtime operations, 16 terminal checks, eight task steps, eight reviews, eight tool events and four CodeChain operations. They count individual events, not independent scientific answers.

Earlier runs recorded **68 R− events**. Of those, 59 matched notes in the memory vault and nine were confirmed only in the chain records. These earlier runs are excluded from the performance totals.

| Historical error source | Events |
|---|---:|
| Council | 14 |
| Repeated actions | 11 |
| Tool use | 8 |
| Task steps | 6 |
| Truncation | 3 |
| Quality gates | 3 |
| Terminal and failed tests | 19 |
| Introspection | 2 |
| Runtime | 1 |
| JSON decoding | 1 |

Separate controlled tests checked that a failed operation creates an R− record, a verified correction preserves history, disagreement produces Σ signals for both roles, and stale evidence or a negative independent verdict prevents successful completion.

## Evidence

| File | Contents |
|---|---|
| [Campaign report](test/RAPPORT.md) | Original detailed report in French |
| [Platform results](test/plateforme.json) | Hardware, GPU samples, CUDA calls and the 44-test log |
| [Scientific task results](test/resultats.json) | Per-call timings, token counts, numerical checks, file hashes and introspection timelines |
| [Final feedback](test/retours.json) | Recorded feedback and vault matches |
| [Negative feedback blocks](test/r-moins.json) | 18 earlier failures and avoidance rules |
| [Additional history](test/historique.json) | 50 earlier negative events |
| [SHA-256 manifest](test/SHA256SUMS) | Checksums for the six published evidence files |

The evidence directory contains recorded results. Reproducing the original campaign in full also requires its test scripts, prompts and input fixtures. The checksums verify the published files against the manifest.
