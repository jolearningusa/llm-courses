# Annotated bibliography, tutorials and implementation references

Checked against primary web sources on **2026-10-26**. **Core** means assigned foundation; **advanced** means selected sections/project reading; **reference** means implementation or documentation to consult. Paper abstracts establish scope; deeper design/evaluation review is identified in [research_review.md](research_review.md). Repository review here covers documentation/interfaces, not installed or benchmarked code.

## Workloads and performance models

- **Core — How To Scale Your Model: All About Rooflines**, Austin et al., 2025. [Book chapter](https://jax-ml.github.io/scaling-book/roofline/). Compute, memory and interconnect bounds; adapt rates to the actual device.
- **Reference — A Survey of LLM Inference Systems**, arXiv:2506.21901. [Paper](https://arxiv.org/abs/2506.21901). Taxonomy and vocabulary; use primary system papers for mechanism claims.
- **Reference — A Survey on Efficient Inference for Large Language Models**, arXiv:2404.14294. [Paper](https://arxiv.org/abs/2404.14294). Broad data/model/system optimization landscape; context beyond the core systems syllabus.
- **Core primer — GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints**, Ainslie et al., arXiv:2305.13245. [Paper](https://arxiv.org/abs/2305.13245). KV-head reduction as an architecture/quality choice.
- **Core primer — DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model**, DeepSeek-AI et al., arXiv:2405.04434. [Paper](https://arxiv.org/abs/2405.04434). MLA and expert workloads; inspect actual cached-state representation.
- **Core selected sections — DeepSeek-V3 Technical Report**, DeepSeek-AI et al., arXiv:2412.19437. [Paper](https://arxiv.org/abs/2412.19437). Low-precision and communication-aware systems example; model quality results are background.
- **Advanced primer — Mistral 7B**, Jiang et al., arXiv:2310.06825. [Paper](https://arxiv.org/abs/2310.06825). GQA/windowed attention example; architecture support matters.
- **Advanced primer — Mamba: Linear-Time Sequence Modeling with Selective State Spaces**, Gu and Dao, arXiv:2312.00752. [Paper](https://arxiv.org/abs/2312.00752). Different state/computation contract; do not label it exact Transformer attention.

## Kernels, attention and precision

- **Core — FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness**, Dao et al., arXiv:2205.14135. [Paper](https://arxiv.org/abs/2205.14135). Tiling and online softmax reduce HBM traffic.
- **Core — FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning**, Dao, arXiv:2307.08691. [Paper](https://arxiv.org/abs/2307.08691). Parallelism/work partitioning beyond the IO argument.
- **Advanced — FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision**, Shah et al., arXiv:2407.08608. [Paper](https://arxiv.org/abs/2407.08608). Hopper-specific pipeline/precision example.
- **Advanced — FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling**, Zadouri et al., arXiv:2603.05451. [Paper](https://arxiv.org/abs/2603.05451), [design/evaluation](https://arxiv.org/html/2603.05451v1). Blackwell-era pipelines, load balance and CuTe DSL; baseline versions affect comparisons.
- **Core selected sections — FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving**, Ye et al., arXiv:2501.01005. [Paper](https://arxiv.org/abs/2501.01005), [runtime design](https://arxiv.org/html/2501.01005v2). Storage formats, planning and dynamic scheduling alongside kernels.
- **Advanced — SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models**, Xiao et al., arXiv:2211.10438. [Paper](https://arxiv.org/abs/2211.10438). Activation/weight transformations for W8A8.
- **Advanced — AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration**, Lin et al., arXiv:2306.00978. [Paper](https://arxiv.org/abs/2306.00978). Weight-only quantization and activation-aware scaling.
- **Core — TorchAO: PyTorch-Native Training-to-Serving Model Optimization**, Or et al., arXiv:2507.16099. [Paper](https://arxiv.org/abs/2507.16099). Training/serving optimization across PyTorch integrations.

## Distributed training

- **Core — ZeRO: Memory Optimizations Toward Training Trillion Parameter Models**, Rajbhandari et al., arXiv:1910.02054. [Paper](https://arxiv.org/abs/1910.02054). Shard training state; account for each dtype and transient buffer.
- **Core — PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel**, Zhao et al., arXiv:2304.11277. [Paper](https://arxiv.org/abs/2304.11277). State lifetime/collective scheduling; pair historical design with current FSDP2 APIs.
- **Advanced foundation — Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism**, Shoeybi et al., arXiv:1909.08053. [Paper](https://arxiv.org/abs/1909.08053). Intra-layer model parallelism.
- **Core — Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM**, Narayanan et al., arXiv:2104.04473. [Paper](https://arxiv.org/abs/2104.04473). Composing parallelism and pipeline schedules.
- **Core — Reducing Activation Recomputation in Large Transformer Models**, Korthikanti et al., arXiv:2205.05198. [Paper](https://arxiv.org/abs/2205.05198). Sequence parallelism and selective recomputation; connect memory savings to step time.
- **Reference — FSDP2 tutorial**. [Official tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html). Implementation path to check when releasing L12.
- **Reference — Distributed checkpointing**. [Official API](https://docs.pytorch.org/docs/2.14/distributed.checkpoint.html). Save/load and distributed-state handling; recovery experiment must also restore RNG and data position.
- **Reference — TorchTitan**. [Repository](https://github.com/pytorch/torchtitan). Primary PyTorch-native training integration target; record a compatible environment/commit.
- **Reference — Megatron-LM/Core**. [Repository](https://github.com/NVIDIA/Megatron-LM). Training components and reference applications; complementary implementation study.
- **Reference — NeMo / Megatron Bridge**. [Current NeMo docs](https://docs.nvidia.com/nemo/), [Bridge docs](https://docs.nvidia.com/nemo/megatron-bridge/latest/index.html). Current NVIDIA training entry points; legacy NeMo links may lead to Speech.
- **Reference — llm.c**. [Repository](https://github.com/karpathy/llm.c). Inspectable small training path; not a substitute for distributed systems validation.

## Inference systems

- **Core — Orca: A Distributed Serving System for Transformer-Based Generative Models**, Yu et al., OSDI 2022. [USENIX paper/talk](https://www.usenix.org/conference/osdi22/presentation/yu). Iteration scheduling and selective batching.
- **Core — Efficient Memory Management for Large Language Model Serving with PagedAttention**, Kwon et al., arXiv:2309.06180. [Paper](https://arxiv.org/abs/2309.06180). KV allocation/sharing, distinct from attention arithmetic reduction.
- **Core — Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve**, Agrawal et al., arXiv:2403.02310. [Paper](https://arxiv.org/abs/2403.02310). Chunked prefill and scheduling tradeoffs.
- **Core — DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving**, Zhong et al., arXiv:2401.09670. [Paper](https://arxiv.org/abs/2401.09670), [evaluation](https://arxiv.org/html/2401.09670v3). Placement and SLO goodput; check transfer costs.
- **Advanced — SGLang: Efficient Execution of Structured Language Model Programs**, Zheng et al., arXiv:2312.07104. [Paper](https://arxiv.org/abs/2312.07104). Structured execution and prefix reuse; separate paper architecture from today's implementation.
- **Advanced — Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving**, Qin et al., arXiv:2407.00079. [Paper](https://arxiv.org/abs/2407.00079). KV-centric serving with heterogeneous storage tiers.
- **Core — Fast Inference from Transformers via Speculative Decoding**, Leviathan, Kalman and Matias, arXiv:2211.17192. [Paper](https://arxiv.org/abs/2211.17192). Exact-distribution verification/correction with a draft model.
- **Advanced — Accelerating Large Language Model Decoding with Speculative Sampling**, Chen et al., arXiv:2302.01318. [Paper](https://arxiv.org/abs/2302.01318). Complementary speculative sampling formulation.
- **Reference — nano-vLLM**. [Repository](https://github.com/GeeeekExplorer/nano-vllm). Small code-reading target before production runtimes.
- **Reference — vLLM**. [Repository](https://github.com/vllm-project/vllm). Serving integration target; select a backend and record its dispatch.
- **Reference — SGLang**. [Repository](https://github.com/sgl-project/sglang). Alternative serving integration target and prefix-cache study.
- **Reference — TensorRT-LLM**. [Repository](https://github.com/NVIDIA/TensorRT-LLM), [support matrix](https://nvidia.github.io/TensorRT-LLM/reference/support-matrix.html). Optimized NVIDIA inference comparison; model/dtype/GPU support is configuration-specific.
- **Reference — Dynamo / NIXL**. [Dynamo](https://github.com/ai-dynamo/dynamo), [NIXL](https://github.com/ai-dynamo/nixl). Distributed serving versus transfer abstraction; different roles.
- **Reference — Mooncake / LMCache**. [Mooncake code](https://github.com/kvcache-ai/Mooncake), [LMCache](https://github.com/LMCache/LMCache). KV transfer/storage implementation studies.
- **Reference — llama2.c**. [Repository](https://github.com/karpathy/llama2.c). Small C inference path for tracing operator/state lifetimes.

## PyTorch compilers and deployment

- **Core — PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation**, Ansel et al., ASPLOS 2024. [Paper](https://pytorch.org/assets/pytorch2-2.pdf), [official paper/tutorial announcement](https://pytorch.org/blog/pytorch-pytorch-2-paper-tutorial/). Framework-to-compiler path.
- **Reference — torch.compiler and torch.compile**. [Compiler](https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler.html), [API](https://docs.pytorch.org/docs/stable/generated/torch.compile.html), [dynamic shapes](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html). Capture, guards and specialization; pin docs with the lab version.
- **Reference — Custom operators**. [Official tutorials](https://docs.pytorch.org/tutorials/advanced/custom_ops_landing_page.html). Registration, correctness and compiler integration.
- **Core — AOTInductor deployment**. [Official guide](https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler_aot_inductor.html). Exported graph → compiled PT2 archive; C++ deployment and input constraints.
- **Core — ExecuTorch**. [Architecture](https://docs.pytorch.org/executorch/stable/intro-how-it-works.html), [file formats](https://docs.pytorch.org/executorch/stable/file-formats-advanced.html), [upstream](https://github.com/pytorch/executorch). Target lowering, delegates, program/data artifacts and runtime.
- **Reference — TorchAO inference workflows**. [Official guide](https://docs.pytorch.org/ao/stable/workflows/inference.html), [upstream](https://github.com/pytorch/ao). Recipe/hardware support and quality/performance tradeoffs; benchmarks use their own recorded versions.

## NVIDIA hardware and software references

- **Core — Inside the NVIDIA Vera Rubin Platform: Six New Chips, One AI Supercomputer**, NVIDIA, Jan 2026 with update. [Technical article](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/). Platform topology and software context; track changes to platform scope.
- **Core — Inside NVIDIA Rubin GPU Architecture: Powering the Era of Agentic AI**, Alvarez, Mehta and Ghodsian, July 2026. [Technical article](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/). Memory, execution and synchronization mechanisms; vendor source, not independent benchmark.
- **Advanced — NVIDIA Vera Rubin POD: Seven Chips, Five Rack-Scale Systems, One AI Supercomputer**, NVIDIA, March 2026. [Article](https://developer.nvidia.com/blog/nvidia-vera-rubin-pod-seven-chips-five-rack-scale-systems-one-ai-supercomputer). Broader platform boundary; distinguish from NVL72 alone.
- **Reference — Rubin launch claims**. [NVIDIA announcement](https://nvidianews.nvidia.com/news/rubin-platform-ai-supercomputer). Attribution exercise for up-to generational claims, not a lab performance target.
- **Core/reference — CUDA and PTX**. [Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/), [Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/), [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/), [samples](https://github.com/NVIDIA/cuda-samples). Execution/memory/synchronization contracts and architecture support.
- **Reference — Kernel construction and attention**. [CUTLASS](https://github.com/NVIDIA/cutlass), [FlashAttention](https://github.com/Dao-AILab/flash-attention), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [CUDA Tile](https://developer.nvidia.com/cuda/tile), [TileGym](https://github.com/NVIDIA/TileGym). Ownership and support differ; see the library map.
- **Reference — cuBLAS and cuDNN**. [cuBLAS](https://docs.nvidia.com/cuda/cublas/contents.html), [cuDNN](https://docs.nvidia.com/cudnn/overview). Library baselines and graph/epilogue/backend choices.
- **Reference — Transformer Engine and Model Optimizer**. [TE](https://github.com/NVIDIA/TransformerEngine), [ModelOpt](https://github.com/NVIDIA/Model-Optimizer). Training precision management versus model optimization/deployment workflows.
- **Reference — Communication**. [NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html), [device API](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html), [NVSHMEM](https://developer.nvidia.com/nvshmem), [NCCL topology/RDMA troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html). Collective and one-sided/GPU-initiated operations.
- **Reference — MoE kernels and communication**. [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [DeepEP](https://github.com/deepseek-ai/DeepEP). Independent projects for investigating grouped compute and expert dispatch.
- **Reference — I/O and infrastructure**. [GDS/cuFile](https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html), [DALI](https://github.com/NVIDIA/DALI), [DOCA](https://developer.nvidia.com/networking/doca). Different data paths; optional multimodal/DPU scope.
- **Reference — General inference deployment**. [TensorRT](https://github.com/NVIDIA/TensorRT), [Triton Inference Server](https://github.com/triton-inference-server/server). Distinct from LLM execution engines and the Triton kernel compiler.
- **Core/reference — Measurement tools**. [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html), [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html), [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html). Timeline, per-kernel analysis and memory/race correctness.
- **Reference — Linux heterogeneous memory**. [HMM](https://docs.kernel.org/mm/hmm.html). Host/device virtual-memory coordination; not a guarantee that managed memory is always faster.

## AMD and portable implementation references

- **Core comparison — HIP**. [Official documentation](https://rocm.docs.amd.com/projects/HIP/en/latest/). Programming/runtime model and porting reference.
- **Core comparison — rocBLAS / hipBLASLt**. [rocBLAS](https://rocm.docs.amd.com/projects/rocBLAS/en/latest/), [hipBLASLt](https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/). BLAS and flexible GEMM/tuning roles.
- **Core comparison — Composable Kernel**. [Current monorepository](https://github.com/ROCm/rocm-libraries), [legacy documentation/mirror](https://github.com/ROCm/composable_kernel). Kernel construction; source migration is explicitly documented.
- **Core comparison — AITER**. [Upstream](https://github.com/ROCm/aiter). AI operator library for inference and training, with multiple implementation backends.
- **Core comparison — RCCL / rocSHMEM**. [RCCL](https://rocm.docs.amd.com/projects/rccl/en/latest/), [rocSHMEM](https://rocm.docs.amd.com/projects/rocSHMEM/en/latest/). Multi-GPU collectives and GPU-centric communication.
- **Reference — ROCm profilers**. [Official overview](https://rocm.docs.amd.com/en/latest/components/profiling-tools-overview.html). System/per-kernel measurement and profiling SDK.
- **Reference — PyTorch/ROCm deployment compatibility**. [Installation guide](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html), [compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html). Select validated combinations instead of assuming the latest packages interoperate.

## Courses and tutorials

- **Reference — Stanford CS349E, Efficient ML Inference at Scale**. [Course](https://cs349e.github.io/). Hardware, compilers, kernels and disaggregated serving course structure.
- **Reference — Stanford CS336, Language Modeling from Scratch, Spring 2025**. [Course](https://cs336.stanford.edu/spring2025/). Systems assignment and build/measure teaching style.
- **Reference — Triton tutorials**. [Official gallery](https://triton-lang.org/main/getting-started/tutorials/index.html). Progressive kernel examples; language/compiler, not Triton Inference Server.
- **Core for L3T — Triton fused softmax and interpreter** (reviewed 2026-10-30). [Fused-softmax tutorial](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) (persistent programs looping over rows), [debugging guide](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html) (`TRITON_INTERPRET=1` runs kernels with NumPy on the CPU; no bfloat16 arithmetic or indirect loads), [triton 3.9.0 on PyPI](https://pypi.org/project/triton/3.9.0/).
- **Reference — GPU MODE**. [Lecture materials](https://github.com/gpu-mode/lectures). Selected talks and code; choose a bounded subset for each lab.
- **Reference — NVIDIA TileGym tutorials**. [Tutorial repository](https://github.com/NVIDIA/TileGym). Tile kernel tutorials and examples.

## AgentOS inference and caching

- **Core — Autellix: An Efficient Serving Engine for LLM Agents as General Programs**, arXiv:2502.13965. [Paper](https://arxiv.org/abs/2502.13965). Program-level serving objectives and scheduling; abstract reviewed.
- **Core — Continuum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live**, arXiv:2511.02230. [Paper](https://arxiv.org/abs/2511.02230). Multi-turn KV retention/TTL; abstract reviewed.
- **Core reference — vLLM Automatic Prefix Caching**. [Design](https://docs.vllm.ai/en/latest/design/prefix_caching/). Hash/block identity, references, eviction and isolation; design sections checked.
- **Core reference — llama.cpp server**. [Upstream documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/server). Prompt reuse, slots, RAM caching and save/restore; documented behavior checked, not benchmarked.
- **Reference — GPTCache**. [Repository](https://github.com/zilliztech/GPTCache). Semantic response caching, distinct from KV/prefix caching.
- **Advanced — NVIDIA Vera Rubin Maximizes Intelligence per Dollar for Post-Training**. [NVIDIA article](https://blogs.nvidia.com/blog/nvidia-vera-rubin-post-training-intelligence-per-dollar/). Rollout/training economics; illustrative assumptions and vendor comparisons require attribution.
- **Reference — Vera Rubin platform overview**. [NVIDIA product page](https://www.nvidia.com/en-us/data-center/technologies/rubin/). Current platform positioning alongside detailed architecture articles.

## Pinned L2 implementation references

- **Reference — PyTorch 2.9 autograd**. [Versioned API](https://docs.pytorch.org/docs/2.9/autograd.html). Saved-tensor inspection and backward interface used by the CPU kit.
- **Reference — PyTorch 2.9 compile**. [Versioned API](https://docs.pytorch.org/docs/2.9/generated/torch.compile.html). Full-graph capture and dynamic setting used in the tested L2 environment.

- **Reference — CUTLASS efficient GEMM**. [Current guide](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html). Hierarchical tiling, reuse and pipeline implementation study for L4.

## Revalidation policy

Before teaching a module, read its assigned design/evaluation sections and upstream code at a recorded commit. Before shipping executable labs, record driver/runtime/compiler/framework/library versions, target GPU, supported dtype/model/backend and test results. `latest`, `stable` and repository `main` are moving references. Track pinned API dependencies with the repository's freshness workflow after executable kits exist.

- **L6 numerical contracts**. [PyTorch 2.9 AMP](https://docs.pytorch.org/docs/2.9/amp.html), [Transformer Engine FP8/FP4 primer](https://nvidia.github.io/TransformerEngine/examples/fp8_primer.html). Reviewed 2026-10-26 for operation-specific autocast, scales and target-specific recipes. TorchAO stable docs displayed 0.17 at review; PyPI lists 0.18.0 on 2026-10-28. The lab does not claim that library was installed.

- **L12 distributed mechanisms**. [DDP tutorial](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html), [FSDP2 tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html), [NCCL collective semantics](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html), [RCCL](https://rocm.docs.amd.com/projects/rccl/en/latest/). Reviewed 2026-10-26; tutorial web versions move independently of the pinned torch 2.9.1 CPU implementation.

- **L13 parallelism**. [Training layouts tutorial](https://jax-ml.github.io/scaling-book/training/), [PyTorch 2.9 activation checkpoint API](https://docs.pytorch.org/docs/2.9/checkpoint.html). Pinned inspected TorchTitan/Megatron snapshots and symbols are documented in [the source walkthrough](../labs/kit/training_source_walkthrough.md); no production training-stack execution claimed.

- **L9–L14 mechanisms**. [Megatron Core MoE](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html), [DeepEP](https://github.com/deepseek-ai/DeepEP), [async DCP recipe](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html). Reviewed 2026-10-26 for routing phases, dispatch/combine and checkpoint staging/completion. Production paths not executed.

- **L7 cache layers**. [vLLM design](https://docs.vllm.ai/en/latest/design/prefix_caching/), [SGLang HiCache design](https://docs.sglang.io/docs/advanced_features/hicache_design), [llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server), [GPTCache](https://github.com/zilliztech/GPTCache). Reviewed 2026-10-26; moving flags/defaults must be pinned in student engine experiments.

- **L8 serving**. [DistServe](https://arxiv.org/abs/2401.09670), [DeepSpeed-FastGen](https://arxiv.org/abs/2401.08671), [vLLM disaggregated prefill](https://docs.vllm.ai/en/latest/features/disagg_prefill/). Primary mechanisms reviewed 2026-10-26; paper headline gains are not promised for current engines.

## Optimization decision systems — reviewed 2026-10-27

- **Core — FlashInfer-Bench**, arXiv:2601.00227. [Paper](https://arxiv.org/abs/2601.00227). Workload, evaluation and substitution framework; compare proposed optimization loops with existing work.
- **Reference — Towards Automated Kernel Generation in the Era of LLMs**, arXiv:2601.15727. [Survey](https://arxiv.org/abs/2601.15727). Abstract/scope reviewed; benchmark and taxonomy leads.
- **Reference — TileLang and TileKernels**. [Language](https://github.com/tile-ai/tilelang), [tools](https://www.tilelang.com/tools/index.html), [autotuning](https://www.tilelang.com/programming_guides/autotuning.html), [library](https://github.com/deepseek-ai/TileKernels). Distinguish language/compiler, tuning tools and reusable operators.
- **Reference — Existing serving optimization**. [vLLM auto-tuning](https://github.com/vllm-project/vllm/blob/main/benchmarks/auto_tune/README.md), [DeepInfer](https://github.com/deepseek-ai/DeepInfer), [session-aware hint RFC](https://github.com/vllm-project/vllm/issues/52113). Support and proposal status are bounded in [the review](../notes/optimization_techniques.md).
- **Reference — Deployment composition**. [Torch-TensorRT](https://docs.pytorch.org/TensorRT/user_guide/torch_tensorrt_explained.html), [AOT deployment](https://docs.pytorch.org/TensorRT/user_guide/runtime_performance/aot_inductor.html), [ExecuTorch CUDA backend](https://docs.pytorch.org/executorch/stable/backends/cuda/cuda-overview.html). Selected target/release support must be checked independently.

- **L10 sampling**. [Fast Inference from Transformers via Speculative Decoding, arXiv:2211.17192](https://arxiv.org/abs/2211.17192), [Speculative Sampling, arXiv:2302.01318](https://arxiv.org/abs/2302.01318). Sampling rule/algorithm sections checked for the categorical reference. Agent lifecycle sources remain Autellix/Continuum and the explicitly labeled RFC in the cache notes.

- **L11 pinned APIs**. [PyTorch 2.9 AOTInductor](https://docs.pytorch.org/docs/2.9/torch.compiler_aot_inductor.html), [ExecuTorch 1.0 getting started](https://docs.pytorch.org/executorch/1.0/getting-started.html), [file formats](https://docs.pytorch.org/executorch/stable/file-formats-advanced.html). Actual host CPU artifacts were produced/loaded; current backend documentation is separate from the pinned executed path.

- **L15 updated facts**. [NVL72 product specifications](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/), [July Rubin architecture article](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/), [Dynamo](https://developer.nvidia.com/dynamo), [AITER](https://github.com/ROCm/aiter). Reviewed 2026-10-27; product and architecture rate values are recorded separately in the Rubin note.

- **Capstone evidence**. Reuse the annotated primary references for the selected mechanism and the [release validation record](../VALIDATION.md). No new benchmark or student pilot is implied by publishing the assessment package.

## Programming models beyond CUDA (reviewed 2026-10-28)

Sources for [deck 33](../slides/33_programming_models_beyond_cuda.html) and the operator, fusion and edge slides added to decks 05, 06 and 23. Read on 2026-10-28; status labels and versions move quickly, and no non-NVIDIA kernel was executed.

- **Core — CUDA programming model**. [CUDA Programming Guide §1.2](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html) (13.4.2): host/device, grid/cluster/block/warp of 32, SIMT, memory spaces and the tile model alongside SIMT. NVIDIA's tile layer: [CUDA Tile IR](https://github.com/NVIDIA/cuda-tile) (CUDA 13.1, Apache-2.0 with LLVM exceptions) and [cuTile Python](https://github.com/NVIDIA/cutile-python) (Ampere/Ada/Blackwell; Hopper planned), with [JAX interoperability](https://docs.nvidia.com/cuda/cutile-python/interoperability.html).
- **Core — AMD HIP and its execution model**. [HIP programming model](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/programming_model.html) (runtime API in the same role as CUDA's; shared memory is LDS), [hardware features](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hardware_features.html) (wavefront 64 on CDNA, 32 on RDNA), [HIPIFY](https://rocm.docs.amd.com/projects/HIPIFY/en/latest/).
- **Core — AMD kernel layers**. [CK Tile](https://rocm.docs.amd.com/projects/composable_kernel/en/latest/conceptual/ck_tile/index.html), [FlyDSL](https://rocm.docs.amd.com/projects/FlyDSL/en/latest/index.html), [AITER](https://github.com/ROCm/aiter) (Triton, CK, assembly and FlyDSL backends), [OpenXLA and JAX on ROCm](https://rocm.blogs.amd.com/software-tools-optimization/openxla-jax-rocm/README.html) (2026-06-29; MI350 CI gates XLA PRs).
- **Reference — Running CUDA code elsewhere**. [SCALE](https://scale-docs.pages.dev/stable) (nvcc-compatible compiler for AMD and NVIDIA targets), [ZLUDA](https://github.com/vosen/ZLUDA) (drop-in CUDA for non-NVIDIA GPUs). Third-party tools; check each application and target.
- **Reference — Intel and Apple**. [SYCLomatic](https://www.intel.com/content/www/us/en/developer/articles/technical/syclomatic-new-cuda-to-sycl-code-migration-tool.html) (SYCL is a Khronos C++ standard), [Intel XPU backend for Triton](https://github.com/intel/intel-xpu-backend-for-triton) (out of tree), [Metal Shading Language 4.1](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf) (C++17-based; threadgroups and SIMD-groups), [MLX custom Metal kernels](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html).
- **Core — Tile DSLs**. [Triton](https://github.com/triton-lang/triton) (MIT; NVIDIA CC 8.0+ and AMD ROCm 6.2+; [3.8 release notes](https://github.com/triton-lang/triton/releases)), [TileLang](https://github.com/tile-ai/tilelang) (MIT; TVM-based; per-target status table; [release notes](https://pypi.org/project/tilelang/)), [Pallas](https://docs.jax.dev/en/latest/pallas/) and its [design](https://docs.jax.dev/en/latest/pallas/design/design.html) (Mosaic on TPU, Mosaic GPU; Pallas-to-Triton deprecated), [AWS NKI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/get-started/about/index.html).
- **Core — XLA and its boundaries**. [OpenXLA repositories](https://github.com/openxla) (XLA, StableHLO, Shardy under Apache-2.0), [XLA architecture](https://openxla.org/xla/architecture), [TPU backend is non-OSS (openxla/xla#11599)](https://github.com/openxla/xla/issues/11599), [custom calls and XLA FFI](https://openxla.org/xla/custom_call), [jax-triton](https://github.com/jax-ml/jax-triton), [TVM FFI quickstart](https://tvm.apache.org/ffi/get_started/quickstart.html) (JAX support via `nvidia/jax-tvm-ffi`).
- **Core — New-device integration**. [PrivateUse1 tutorial](https://docs.pytorch.org/tutorials/advanced/privateuseone.html), [dispatcher extension tutorial](https://docs.pytorch.org/tutorials/advanced/extend_dispatcher.html) (operator schema versus per-backend kernel), [Inductor backends for Intel GPU](https://pyvideo.org/pytorch-conference-2023/lightning-talk-adding-backends-for-torchinductor-case-study-with-intel-gpu.html), [Inductor hardware-backend discussion](https://dev-discuss.pytorch.org/t/tac-follow-up-inductor-hw-backend-implementation/2455), [PJRT plugin integration](https://openxla.org/xla/pjrt/pjrt_integration), [TorchTPU](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu) (replaces PyTorch/XLA; `torch.compile` through OpenXLA), [torch.compile get started](https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler_get_started.html) (Inductor generates Triton).
- **Reference — Launch reduction beyond fusion**. [CUDA Graphs best practices](https://docs.nvidia.com/dl-cuda-graph/torch-cuda-graph/best-practices.html), [Llama-1B megakernel](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles), **MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs**, arXiv:2512.22219, [paper](https://arxiv.org/abs/2512.22219). Research results for low-batch latency; not a general serving recommendation.
- **Reference — Edge DSP and NPU stacks**. [ExecuTorch](https://docs.pytorch.org/executorch/main/index.html), [ExecuTorch Cadence backend](https://docs.pytorch.org/executorch/1.3/backends-cadence.html), [ExecuTorch Qualcomm backend](https://docs.pytorch.org/executorch/stable/backends-qualcomm.html), [QNN SDK introduction](https://docs.qualcomm.com/doc/80-63442-10/topic/general_introduction.html), [HTP context binaries](https://docs.qualcomm.com/bundle/publicresource/80-70029-15B/topics/onnx-prepare-model.md), [HTP op packages](https://docs.qualcomm.com/bundle/publicresource/80-63442-10/topics/writing_op_package.md), [LiteRT](https://developers.google.com/edge/litert/overview) and its [Qualcomm NPU delegate](https://developers.google.com/edge/litert/android/npu/qualcomm), [ONNX Runtime QNN EP](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html), [Bolt](https://huawei-noah.github.io/bolt) (Huawei Noah; no Qualcomm "BoltNN" was found).
- **Reference — DSP compilers**. [Cadence XCC](https://docs.zephyrproject.org/3.7.0/develop/toolchains/cadence_xcc.html) (licensed Tensilica SDK), [LLVM Hexagon target](https://llvm.org/docs/doxygen/HexagonTargetMachine_8cpp_source.html), [Halide for Hexagon HVX](https://halide-lang.org/docs/Hexagon.html), [Qualcomm Halide for HVX](https://docs.qualcomm.com/doc/80-PD002-1/topic/halide_for_hvx.html), [TVM Hexagon runtime](https://apache.googlesource.com/tvm/+show/HEAD/src/runtime/hexagon/README.md).

## Model lowering and hardware co-design (reviewed 2026-10-30)

Sources for [deck 34](../slides/34_model_lowering_codesign.html) and the slides added to deck 09 (layer dimensions, convolution algorithms) and deck 14 (block sizes, fused dequantization, KV-cache quantization). Read on 2026-10-30; no lowering pipeline or kernel was run for these slides.

- **Core — Layer dimensions and alignment**. [NVIDIA matrix multiplication background](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html) (16-byte alignment, multiples of 64 on A100, tile and wave quantization). **The Case for Co-Designing Model Architectures with Hardware**, Anthony et al., arXiv:2401.14489, [paper](https://arxiv.org/abs/2401.14489) (GPT-3 2.7B head-count example, 1.18× per layer; GEMMs 68–95% of latency in their setup). [Cloud TPU architecture](https://docs.cloud.google.com/tpu/docs/system-architecture) (MXU 128×128 before v6e, 256×256 on v6e and TPU7x).
- **Reference — Convolution algorithms**. [CUTLASS implicit GEMM convolution](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/implicit_gemm_convolution.html) (GEMM_M = NPQ, GEMM_N = K, GEMM_K = CRS; no materialized im2col). **Fast Algorithms for Convolutional Neural Networks**, Lavin and Gray, arXiv:1509.09308, [paper](https://arxiv.org/abs/1509.09308) (Winograd minimal filtering for small filters).
- **Core — Block-scaled formats**. **Microscaling Data Formats for Deep Learning**, arXiv:2310.10537, [paper](https://arxiv.org/abs/2310.10537) (OCP MX: blocks of 32 with an E8M0 scale). [Introducing NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference) (NVIDIA, 2025-06-24: blocks of 16 with an E4M3 scale plus an FP32 tensor scale).
- **Core — Fused dequantize GEMM**. **MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models**, Frantar et al., arXiv:2408.11743, [paper](https://arxiv.org/abs/2408.11743), [repository](https://github.com/IST-DASLab/marlin) (FP16×INT4, offline weight reshuffle, near 4× up to batch 16–32 on A10).
- **Core — KV-cache quantization**. **KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache**, Liu et al., arXiv:2402.02750, [paper](https://arxiv.org/abs/2402.02750) (keys per channel, values per token). [vLLM quantized KV cache](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/) (`fp8`, `fp8_e4m3`, `fp8_e5m2`; per-tensor or per-head scales; FP8 attention with FlashAttention 3). PagedAttention is listed under Inference systems.
- **Core — Lowering stacks**. IREE [deployment configurations](https://iree.dev/guides/deployment-configurations/), [bare-metal guide](https://iree.dev/guides/deployment-configurations/bare-metal) and [supported frameworks](https://iree.dev/guides/ml-frameworks/). Apache TVM [design and architecture](https://tvm.apache.org/docs/arch/index.html), [external library dispatch (BYOC)](https://tvm.apache.org/docs/arch/external_library_dispatch.html) and [MetaSchedule](https://tvm.apache.org/docs/deep_dive/tensor_ir/tutorials/meta_schedule.html) (static shapes only). OpenXLA [PJRT integration](https://openxla.org/xla/pjrt/pjrt_integration), [PJRT plugins](https://opensource.googleblog.com/2024/03/pjrt-plugin-to-accelerate-machine-learning.html) (Google, 2024-03: CUDA, Apple Metal, Intel GPU), [tt-xla](https://github.com/tenstorrent/tt-xla) (Tenstorrent's PJRT device; StableHLO to tt-mlir).

## Tile pipeline scheduling (reviewed 2026-10-30)

Sources for the three slides added to [deck 10](../slides/10_async_kernel_pipelines.html) after "Persistent scheduling": who arranges load and compute inside a block, across the N compute units and across a whole model. Read on 2026-10-30; no kernel was run for these slides. A longer annotated list was given to the course author separately.

- **Core — Compiler-built pipelines**. [triton.Config](https://triton-lang.org/main/python-api/generated/triton.Config.html) (`num_stages`: stages used when software-pipelining loops; mainly matmul on SM80+). **TileLang: A Composable Tiled Programming Model for AI Systems**, arXiv:2504.17577, [paper](https://arxiv.org/abs/2504.17577) (`T.Pipelined`, layout inference, automatic warp specialization on Hopper). **Tawa: Automatic Warp Specialization for Modern GPUs with Asynchronous References**, arXiv:2510.14719, [paper](https://arxiv.org/abs/2510.14719) (up to 1.1× cuBLAS GEMM on H100; matches FlashAttention-3).
- **Reference — Hand-built pipelines**. **ThunderKittens: Simple, Fast, and Adorable AI Kernels**, arXiv:2410.20399, [paper](https://arxiv.org/abs/2410.20399) (warp tiles, a load-compute-store-finish block template, persistent grids and block order).
- **Core — Work across N units**. **Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU**, Osama et al., arXiv:2301.03598, [paper](https://arxiv.org/abs/2301.03598) (fixed grid, even split of MAC-loop iterations, partial-tile fix-up; up to 6.7× over cuBLAS on A100 across 32,824 shapes). MPK, arXiv:2512.22219, is listed under "Programming models beyond CUDA" (tasks linked by events, no kernel launches during execution; up to 1.7× lower latency than vLLM and SGLang).
- **Reference — Spatial chips**. [TT-Metalium guide](https://github.com/tenstorrent/tt-metal/blob/main/METALIUM_GUIDE.md) (Tensix: reader, compute and writer kernels joined by circular buffers in 1.5 MB SRAM; 2D torus NoC).

## Inference engines compared (reviewed 2026-10-30)

Sources for [deck 35](../slides/35_inference_engines_compared.html). Read on 2026-10-30 from project READMEs, documentation, release pages and PyPI; no engine was installed or run, and the deck makes no speed comparison. Versions and star counts are as of that date; the serving-engine versions are tracked in `tracked_sources.json`.

- **Core — llama.cpp**. [Repository](https://github.com/ggml-org/llama.cpp) (MIT; backends table, 1.5–8-bit integer quantization; build b11936 on 2026-10-27, [releases](https://github.com/ggml-org/llama.cpp/releases)), [llama-server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) (`-np`, `--cont-batching`, `--kv-unified`, `cache_prompt`, `--cache-reuse`, `--cache-ram`, `-ctk`/`-ctv`, `-ngl`, `--split-mode`, speculative decoding, OpenAI and Anthropic APIs), [llama-quantize README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) (k-quants, i-quants, `--imatrix`), [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) (layout, alignment and mmap, tokenizer and chat-template metadata).
- **Reference — Ollama**. [Repository](https://github.com/ollama/ollama) (MIT; llama.cpp listed as its backend), [releases](https://github.com/ollama/ollama/releases) (v0.40.12 on 2026-10-27, MLX and llama.cpp updates), [Ollama's new engine for multimodal models](https://ollama.com/blog/multimodal-models) (2025-05-15; Go engine on GGML), [OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility).
- **Reference — MLX**. [mlx-lm](https://github.com/ml-explore/mlx-lm) (MIT; convert/quantize, prompt cache, batch and distributed generation, LoRA), [mlx_lm.server](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md) ("not recommended for production"). mlx 0.32.4 and mlx-lm 0.32.2 on PyPI.
- **Core — vLLM**. [Repository](https://github.com/vllm-project/vllm) (Apache-2.0; feature, parallelism and hardware lists; 0.32.0 on PyPI, 2026-10-18), [GGUF support](https://docs.vllm.ai/en/stable/features/quantization/gguf/) (out-of-tree `vllm-gguf-plugin`, "highly experimental and under-optimized"). PagedAttention is listed under Inference systems.
- **Core — SGLang**. [Repository](https://github.com/sgl-project/sglang) (Apache-2.0; runtime features, hardware list, project adoption claims; 0.5.23 on PyPI, 2026-10-30), [documentation](https://docs.sglang.io/).
- **Reference — TensorRT-LLM**. [Repository](https://github.com/NVIDIA/TensorRT-LLM) (Apache-2.0; "architected on PyTorch"; 1.2.1 stable and 1.4.0rc2 pre-release on PyPI), [trtllm-serve](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/commands/trtllm-serve/trtllm-serve.rst) (OpenAI-compatible endpoints, `/metrics`).
- **Reference — Status of TGI**. [text-generation-inference](https://github.com/huggingface/text-generation-inference) (maintenance mode; recommends vLLM, SGLang, llama.cpp and MLX).

## Project appendix research

The [project research review](project_research_review.md) records versioned primary papers, the sections examined and narrow project questions, reviewed 2026-10-29. It includes KernelBench (arXiv:2502.10517), FlashInfer-Bench (arXiv:2601.00227), KernelEvolve (arXiv:2512.23236), Ansor (arXiv:2006.06762), Mirage (arXiv:2405.05751), the runtime-share study (arXiv:2609.21058), and Cache Engineering for Agents / AKV (arXiv:2610.28577), alongside the serving/cache/precision papers listed above. The [appendix](../projects/COURSE_APPENDIX.md) separates established mechanisms from proposed experiments; paper headline results are not reproduced measurements for the course.

## Autoregressive decoding and bottleneck diagnosis

Sources for [deck 36](../slides/36_inference_bottlenecks.html), reviewed 2026-10-30. The [annotated review](inference_bottlenecks_review.md) gives examined sections, workload scope and limitations. Primary readings: **Efficiently Scaling Transformer Inference** (arXiv:2211.05102), **Splitwise** (arXiv:2311.18677), **Sarathi-Serve** (arXiv:2403.02310), **Speculative Decoding** (arXiv:2211.17192), **Qrita** (arXiv:2602.01518), and **Guess-Verify-Refine / GVR** (arXiv:2604.22312). Also compare How To Scale Your Model, FlashInfer sorting-free sampling, the Hazy Research Llama-1B megakernel case, NVIDIA CUDA Graph guidance and TensorRT-LLM sampling/beam-search documentation. No new GPU results are claimed.

## Inference accelerator architectures and co-design (reviewed 2026-11-01)

Sources for [deck 40](../slides/40_inference_accelerator_architectures.html). The [annotated evidence review](accelerator_architectures_review.md) records every specification, primary links, user-provided media leads, roadmap changes and code boundaries.

- **Core — Systolic arrays and dataflow**: Jouppi et al., *In-Datacenter Performance Analysis of a Tensor Processing Unit*, arXiv:1704.04760; Sze et al., *Efficient Processing of Deep Neural Networks: A Tutorial and Survey*, arXiv:1703.09039, §V-B. Read Google's array tutorial alongside the stationary-dataflow taxonomy. Historical TPU-v1 performance is not a current GPU comparison.
- **Core — Chips**: Google's TPU7x table and TPU architecture guide; Huawei's CANN AI Core documentation; Alibaba's May M890 and September V900 press releases and PAI 810E deployment documentation. Hardware peaks, vendor claims and release forecasts are separate.
- **Core — Tile DSLs**: TileLang, *A Composable Tiled Programming Model for AI Systems*, arXiv:2504.17577, §§3–4; pinned TileLang language guide and GEMM example; Triton's official GEMM tutorial. Single-tile excerpts illustrate source-level memory scopes, not measured performance.
- **Reference — Deployment constraints**: NVIDIA CUDA SIMT/tile and TensorRT quantization guides; Alibaba's July SAIL announcement; dated January 2025 BIS semiconductor-control announcement. All direct links and precise reading scope are in the evidence review.

## Teaching/reference split for supplements (2026-11-01)

The optional [lowering](../notes/lowering_codesign_reference.md), [engine](../notes/inference_engines_reference.md) and [accelerator](../notes/accelerator_codesign_reference.md) handouts preserve source links and worksheets outside the projected lecture path. Rechecked IREE/TVM/PJRT integration, llama-server split/cache options, GGUF format/plugin limitations, MLX-LM server scope, and current project READMEs. The source-based edit supplies no new executed performance results; no installed version is implied by a moving documentation page.

## Course mechanism illustrations — 2026-11-01

The [figure-source inventory](figure_sources.md) maps all 164 mechanisms to lecture pages and sources. The visual revision adds original diagrams informed by official CUDA pipeline, PyTorch compiler/autograd/FSDP/DCP, Triton, ExecuTorch, IREE, NCCL, AMD HIP, TVM, PJRT and GGUF documentation plus the attention, paging, scheduling, disaggregation and speculative-decoding papers cited above. Newly checked moving documentation supports conceptual responsibilities; existing lab versions and API contracts are not silently upgraded. All charts/timelines introduced in this revision are explicitly schematic, not benchmark results.


## ExecuTorch monitoring versus qualification — reviewed 2026-11-07

- **Registry observation:** [ExecuTorch PyPI JSON](https://pypi.org/pypi/executorch/json) reported 1.6.0; [the version-specific project page](https://pypi.org/project/executorch/1.6.0/) is an artifact-discovery source, not runtime-test evidence.
- **Documentation observation:** [stable getting started](https://docs.pytorch.org/executorch/stable/getting-started.html) rendered a 1.5 documentation title; [the 1.0 getting-started page](https://docs.pytorch.org/executorch/1.0/getting-started.html) describes the historical install/export/run workflow. The matching versioned 1.6 documentation was not established in this pass. Direct scripted access to the docs returned 403; the web reader supplied the accessible stable/1.0 pages.
- **Course evidence:** [monitoring note](executorch_monitoring_2026_11.md) records the compare rule and qualification gates. The L11 unquantized XNNPACK CPU baseline remains ExecuTorch 1.0.0 / torch 2.9.1, with its original 2026-10-27 verification date. No new runtime was installed, no dependency pin was advanced, and no old artifact was tested against a new loader.

## vLLM source-identity supplement (2026-11-08)

Deck 35 slide 20 uses the [dated evidence and reproduction note](vllm_source_identity_2026_11.md) and [manifest](vllm_source_identity_2026_11.json). Primary sources: [PyPI exact-version metadata](https://pypi.org/pypi/vllm/0.33.0/json), [Git tag ref](https://api.github.com/repos/vllm-project/vllm/git/ref/tags/v0.33.0), its [annotated tag object](https://api.github.com/repos/vllm-project/vllm/git/tags/3a4d82f569a9f57054ba81633e9b6c73b34b51fe), and the pinned [NIXL facade](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py) and [compatibility page](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/docs/features/nixl_connector_compatibility.md). The sdist digest and declared commit match; two sampled files match upstream bytes. The release REST endpoint still returned 404. No installability, full-tree/build provenance, connector execution or speed claim follows; the historical 0.32 comparison cohort and tracker stay intact.

## TileLang GEMM source walkthrough (2026-11-09)

The [dated walkthrough](tilelang_gemm_walkthrough_2026_11.md) pins author commit `72d986e1c45ba8e81f7611eb6835c9bece097d60`: [GEMM implementation](https://github.com/tile-ai/tilelang/blob/72d986e1c45ba8e81f7611eb6835c9bece097d60/examples/gemm/example_gemm.py), [pipeline guide](https://github.com/tile-ai/tilelang/blob/72d986e1c45ba8e81f7611eb6835c9bece097d60/docs/programming_guides/software_pipeline.md), [language guide](https://github.com/tile-ai/tilelang/blob/72d986e1c45ba8e81f7611eb6835c9bece097d60/docs/programming_guides/language_basics.md), [copy definitions](https://github.com/tile-ai/tilelang/blob/72d986e1c45ba8e81f7611eb6835c9bece097d60/tilelang/language/copy_op.py), [bounds pass](https://github.com/tile-ai/tilelang/blob/72d986e1c45ba8e81f7611eb6835c9bece097d60/src/transform/legalize_safe_memory_access.cc) and linked author tests. Deck 40 slides 19/21 use original memory-flow and coverage/verification diagrams. Source reading and integer arithmetic establish no generated-code, device correctness, support or performance result; the earlier paper/cohort and tested dependency pins remain unchanged.

## FA4 SM100 source walkthrough (2026-11-09)

The [dated worksheet](fa4_sm100_walkthrough_2026_11.md) fixes author commit `c055bdc6444a1a1984082a64b7fd62d6cb42a93d`: [CuTeDSL scope](https://github.com/Dao-AILab/flash-attention/blob/c055bdc6444a1a1984082a64b7fd62d6cb42a93d/flash_attn/cute/README.md), [host interface](https://github.com/Dao-AILab/flash-attention/blob/c055bdc6444a1a1984082a64b7fd62d6cb42a93d/flash_attn/cute/interface.py), [SM100 forward](https://github.com/Dao-AILab/flash-attention/blob/c055bdc6444a1a1984082a64b7fd62d6cb42a93d/flash_attn/cute/flash_fwd_sm100.py) and [softmax state](https://github.com/Dao-AILab/flash-attention/blob/c055bdc6444a1a1984082a64b7fd62d6cb42a93d/flash_attn/cute/softmax.py). Deck 12's original dependency and qualification diagrams separate source semantics from target evidence. The earlier FA4 paper reading remains historical; scalar rescale arithmetic supplies no author-kernel, GPU or benchmark result.

## Rubin specification / claim recheck — 2026-11-10

Deck 24 / L15 selected rows: [NVL72 product table](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/), [vendor-linked datasheet](https://dam-cdn.nvd.orangelogic.com/AssetLink/56p68o47y6f1yucpubl0ump1c0aif422.pdf) printed pp. 3/8/9, [July 21 architecture article](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/), and [May 31 production-ramp release](https://nvidianews.nvidia.com/news/vera-rubin-full-production-agentic-ai-factory). The [dated source ledger](rubin_spec_evidence_2026_11.md) preserves conflicting rate scopes, table-column differences, sparse/dense and workload conditions. Vendor status is not local qualification. Other hardware/library rows remain separate audit work; the original 2026-10-27 case study stays dated as history.

## Selected Ironwood source recheck — 2026-11-11

[Evidence ledger](ironwood_spec_evidence_2026_11.md): [TPU7x system documentation](https://docs.cloud.google.com/tpu/docs/tpu7x), [service release notes](https://docs.cloud.google.com/tpu/docs/release-notes), and [2025-11-06 vendor announcement](https://cloud.google.com/blog/products/compute/ironwood-tpus-and-new-axion-based-vms-for-your-ai-workloads). Selected unit/exposure/status claims only; no installed runtime or hardware qualification.

## Selected Zhenwu source recheck — 2026-11-12 UTC

[Claim ledger](zhenwu_claim_evidence_2026_11.md): [May M890 announcement](https://www.alibabacloud.com/en/press-room/alibaba-announces-comprehensive-full-stack-ai?_p_lc=1), [September V900 roadmap](https://www.alibabacloud.com/en/press-room/alibaba-unveils-roadmap-on-full-stack-ai-strategy), [PAI 810E deployment guide](https://www.alibabacloud.com/help/en/pai/use-cases/one-click-deploy-deepseek). Old keynote fetch remains unresolved; no installed runtime or measured performance qualification.

## Selected AMD support reading — 2026-11-12 UTC

[Evidence and response identities](amd_support_evidence_2026_11.md): [ROCm 10.1.0 matrix](https://rocm.docs.amd.com/en/docs-10.1.0/compatibility/compatibility-matrix.html), [AMD GPU specification table](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html), [hipBLASLt precision](https://rocm.docs.amd.com/projects/hipBLASLt/en/docs-10.1.0/reference/data-type-support.html) and [installation](https://rocm.docs.amd.com/projects/hipBLASLt/en/docs-10.1.0/install/install.html). Selected target/type scope, no installed stack or measured kernel.

## Selected Ascend mode review — 2026-11-12 UTC

[Reading cohort and response identities](ascend_mode_evidence_2026_11.md): [Ascend C Basic Architecture, CE/850](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/850/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html) and [earlier TBE AI Core overview, commercial/800](https://www.hiascend.com/doc_center/source/en/canncommercial/800/opdevg/tbeaicpudevg/atlasopdev_10_0008.html). Selected mode/product scope, not latest SDK or target qualification.

## ExecuTorch CPU compatibility — checked 2026-11-14 UTC

[1.0 getting started](https://docs.pytorch.org/executorch/1.0/getting-started.html); [1.6 source documentation at 4776f71](https://github.com/pytorch/executorch/blob/4776f71b6f0daa5dfc7d758d5836fc1cc0d40154/docs/source/getting-started.md), selected runtime and XNNPACK partitioner source, and version-specific PyPI artifacts. The [executed matrix](executorch_cpu_compatibility_2026_11.md) records two installed toolchains and four actual trusted-artifact load/execute cells, not a broad compatibility or performance guarantee. Deck 23’s final EN/ZH diagram is original course artwork.

## Distributed restart supplement — verified 2026-11-14 UTC

[TorchTitan pinned631d544](https://github.com/pytorch/torchtitan/tree/631d544b1f6794ecfeca734a7bba861e03ddd5e3), selected Llama3 recipe/FSDP2/checkpointer/Grain sources; [PyTorch2.9 DCP API](https://docs.pytorch.org/docs/2.9/distributed.checkpoint.html); [FSDP2 tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html), rendered2.15. [Dated source and execution note](distributed_resume_2026_11.md) separates source reading from actual Torch2.9.1 CPU DDP/Gloo/DCP restart and unqualified author/GPU/FSDP2 recovery. Deck29 slide17 uses original course diagrams in both languages, outside the unchanged164 managed mechanism assets.

## L1 percentile worksheet — checked 2026-12-06

The [measurement handout](../labs/kit/handouts/lab01_measurement.md) adds original synthetic
sample sets, executed against the existing nearest-rank `measurement.summarize` helper.
Primary API readings: Python 3.14 [statistics.quantiles](https://docs.python.org/3.14/library/statistics.html#statistics.quantiles)
(method conventions differ from this kit) and [time.perf_counter](https://docs.python.org/3.14/library/time.html#time.perf_counter)
(elapsed-time semantics). Local fixture execution used Python 3.9.6; reading the 3.14 docs
does not upgrade or qualify the runtime. No constructed duration is a collected benchmark.

## L0 crossover worksheet — checked 2026-12-09

The [worked roofline exercise](../labs/kit/handouts/lab00_budgets.md) revisits the existing
[How To Scale Your Model roofline chapter](https://jax-ml.github.io/scaling-book/roofline/),
compute/bandwidth bound definitions. Original shape/rate arithmetic is checked against
`budgets.gemm`; supplied rates are classroom assumptions, not measured device capability.
The exact integer crossover and a sparse sweep's first matching entry are distinguished.

## L7 failed-admission ownership worksheet — checked 2026-12-13

[vLLM V1 prefix-cache design, Block Allocation](https://docs.vllm.ai/en/latest/design/prefix_caching/#block-allocation),
rolling documentation: capacity checking precedes touching computed blocks. The
[L7 worksheet](../labs/kit/handouts/lab07_cache.md) contrasts this with the original
course model's incremental reference rollback, which can retain idle token keys.
Executed logical state transitions do not establish computed KV, actual vLLM behavior
or serving latency. No tracked runtime qualification is advanced.

## L8 replay boundary worksheet — checked 2026-12-16

[vLLM chunked prefill](https://docs.vllm.ai/en/latest/configuration/optimization/#chunked-prefill),
rolling documentation, batches decode and prefill work under token budgets. The
[L8 worked trace](../labs/kit/handouts/lab08_scheduling.md) derives the separate course
model's admission, decode-ready snapshot and iteration-end visibility rules. Costs
are constructed virtual time; no engine execution, GPU throughput or production
latency measurement is claimed.

## L6 int4 group/byte worksheet — checked 2026-12-19

- [Python 3.12 struct: byte order, size and alignment](https://docs.python.org/3.12/library/struct.html#byte-order-size-and-alignment), versioned documentation, little-endian standard sizes and the four-byte float format. L6's exact nibble order, continuous packing across quantization groups and excluded storage costs derive from the unchanged course-owned `precision_lab.py`; this original CPU fixture is not a vendor-format, kernel, throughput or model-quality validation.

## L3 softmax shift controls — checked 2026-12-22

- [SciPy 1.18.0 softmax Notes](https://docs.scipy.org/doc/scipy-1.18.0/reference/generated/scipy.special.softmax.html#notes), versioned official documentation: shifting to avoid overflow. The original L3 positive/negative-logit and scale-change controls execute the unchanged standard-library `reductions.softmax`, not SciPy or a device kernel. Exact-arithmetic shift invariance does not guarantee every floating-point probability's relative accuracy; no performance or runtime qualification is claimed.

## L12 ring byte/time ledger — checked 2026-12-25

- [NVIDIA nccl-tests performance guide, AllReduce](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md#allreduce), rolling official source: algorithm bandwidth S/t and allreduce bus-bandwidth normalization 2(p−1)/p. The original standard-library worksheet decomposes unchanged `ring_seconds` assumptions into per-rank directional traffic and latency, with an equal-term crossover. It does not run NCCL, Gloo, RCCL or GPU collectives, qualify their configuration, or measure physical throughput.
