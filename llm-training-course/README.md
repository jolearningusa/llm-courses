# LLM Training and Post-Training

Read the papers behind how today's language models are trained, one method at a time: pre-training data and recipes, training at scale, long context, supervised fine-tuning, parameter-efficient tuning, RLHF, direct preference methods, RL for reasoning, distillation, safety tuning and evaluation.

**Status, 2026-11-07: complete, all eleven parts published.** The course map deck, the four Part I decks on the pre-training recipe (AdamW and learning-rate schedules, batch size and μP, training stability, Muon), the four Part II decks on pre-training data (web corpora, deduplication and quality filtering, mixtures and repetition, code, math and synthetic data with mid-training), the two Part III decks on training at scale (parallelism, low-precision training), the two Part IV decks on long context and continual pre-training, the three Part V decks on supervised fine-tuning (instruction tuning, instruction data, Tülu 3 end to end), the two Part VI decks on parameter-efficient tuning (adapters, prefix tuning and LoRA; QLoRA, DoRA and what LoRA forgets), the four Part VII decks on RLHF (learning from human preferences, PPO and InstructGPT, RLHF at scale, Constitutional AI and RLAIF), the three Part VIII decks on direct preference methods (DPO; IPO, KTO, ORPO and SimPO; online preference learning and DPO against PPO), the four Part IX decks on RL for reasoning (verifiers and process rewards; GRPO and RLOO; RLVR with DeepSeek-R1, Kimi k1.5 and Tülu 3; DAPO, Dr. GRPO and test-time compute), the two Part X decks on distillation (knowledge distillation and sequence-level KD; MiniLLM, on-policy distillation, Gemma 2 and R1's distilled models), the three Part XI decks (safety tuning and its attacks; evaluating LLMs; the capstone), labs L0 to L9, the syllabus (34 decks in eleven parts, ten CPU labs, weekly plan, assessment) and the bibliography (98 sources, each checked on its arXiv or blog page) are in place.

[Research audit, 2026-11-07](references/research_audit_2026_11.md): checked readings, compatibility findings, prioritized updates and potential projects. Proposed experiments are distinguished from executed results.

## Start here

- [Course map deck](slides/00_course_map.html): the whole course on 11 slides.
- [Syllabus](SYLLABUS.md): parts, decks, weekly plan, labs and assessment.
- [Bibliography](references/bibliography.md): every paper, grouped by the deck that reads it.
- [Labs](labs/): CPU-only exercises with their own checks (`python -m unittest` in each lab folder).

## What the course covers

The course follows one model from raw web text to a chat and reasoning model.

- **The pre-training recipe.** The next-token loss, AdamW, warm-up and WSD schedules, batch size and μP, loss spikes and how reports keep training stable, Muon.
- **Pre-training data.** Web corpora, deduplication and quality filtering, data mixtures and repetition, code, math and synthetic data, and mid-training.
- **Training at scale.** Data, tensor and pipeline parallelism as a model builder sees them, and mixed-precision and FP8 training.
- **Long context and continued pre-training.** Extending the context window with continued training, and adapting a model to a new domain without forgetting.
- **Supervised and parameter-efficient fine-tuning.** Instruction tuning, instruction data, an open post-training recipe end to end, LoRA and QLoRA.
- **Preferences.** Reward models, PPO and InstructGPT, RLHF at scale, AI feedback, DPO and its variants, online preference learning.
- **RL for reasoning.** Verifiers and process rewards, GRPO, RL with verifiable rewards (DeepSeek-R1), and the fixes that followed.
- **Distillation, safety and evaluation.** Off- and on-policy distillation, safety tuning and its attacks, benchmarks, judges and contamination.

Every paper deck follows the same five steps: the problem, the method, the evidence in the paper, the training impact, and what later reports kept or dropped.

## Audience and prerequisites

Engineers and students who can read a model card and want to know how each training stage behind it works, what it costs and when it fails. You need Python, NumPy, probability and the basics of neural-network training (a loss, backpropagation, SGD, softmax and cross-entropy); labs L1, L3, L5 and L7 also use PyTorch. All labs run on a laptop CPU with tiny models or toy distributions.

Classic architectures such as MLPs, CNNs, RNNs and LSTMs, and the basics of training them, are taught in [ML 101: Neural Network Foundations](../ml101-neural-networks-course/), not here. Model architecture is taught in [LLM Transformer Architecture](../llm-transformer-architecture-course/) and the systems side of training (kernels, collectives, sharding, checkpointing) in [Efficient LLM Computing Systems](../llm-compute-systems-course/). This course links to their decks where topics overlap instead of repeating them; the [syllabus](SYLLABUS.md#decks-this-course-links-to) lists each link.

## Slide decks

| Deck | Teaching use |
|---|---|
| [Course map](slides/00_course_map.html) (11 slides) | Week 1: the stages from web text to a chat model, the loss each stage optimizes, how each paper deck is built |
| **Part I. The pre-training recipe** | |
| [01 The training loop: AdamW and learning-rate schedules](slides/01_training_loop.html) (10 slides) | Week 1: Adam, decoupled weight decay, warm-up/cosine/WSD; L1 includes a dated600-step CPU table replay |
| [02 Batch size and hyperparameter transfer](slides/02_batch_size_mup.html) (11 slides) | Week 1: the gradient noise scale and critical batch, batch ramps, μP and μTransfer; lab L0 |
| [03 Training stability](slides/03_training_stability.html) (10 slides) | Week 2: PaLM's loss spikes and z-loss, small-scale proxies and QK-norm, the OLMo 2 recipe; lab L1; remaining L1 replay |
| [04 Muon](slides/04_muon.html) (10 slides) | Week 2: orthogonalized updates by Newton-Schulz, Moonlight's scaling, QK-Clip in Kimi K2; labs L0, L1 |
| **Part II. Pre-training data** | |
| [05 Web corpora](slides/05_web_corpora.html) (10 slides) | Week 3: CCNet, The Pile, RefinedWeb and Dolma; the stages every pipeline shares; lab L2 |
| [06 Deduplication and quality filtering](slides/06_dedup_quality.html) (10 slides) | Week 3: exact and MinHash dedup, FineWeb and FineWeb-Edu, DataComp-LM's classifier; lab L2 |
| [07 Data mixtures and repetition](slides/07_mixtures_repetition.html) (9 slides) | Week 4: DoReMi, RegMix, the value of repeated tokens; lab L2 |
| [08 Code, math and synthetic data, and mid-training](slides/08_code_math_synthetic.html) (9 slides) | Week 4: phi-1, the DeepSeekMath corpus, annealing in Llama 3 and OLMo 2; lab L2 |
| **Part III. Training at scale** | |
| [09 Parallelism for model builders](slides/09_parallelism.html) (9 slides) | Week 5: ZeRO, Megatron tensor parallelism, GPipe, 3D parallelism, sequence parallelism and selective recomputation; lab L0 |
| [10 Low-precision training](slides/10_low_precision.html) (9 slides) | Week 5: mixed precision and loss scaling, BF16, the FP8 formats, DeepSeek-V3's fine-grained FP8; lab L0 |
| **Part IV. Long context and continued pre-training** | |
| [11 Long-context continued pre-training](slides/11_long_context.html) (9 slides) | Week 6: Llama 2 Long's RoPE base, per-source length upsampling, ProLong, Llama 3's six stages |
| [12 Domain-adaptive and continual pre-training](slides/12_continual_pretraining.html) (8 slides) | Week 6: DAPT and TAPT, re-warming, re-decaying and replay, infinite schedules; paper critique 1 |
| **Part V. Supervised fine-tuning** | |
| [13 Instruction tuning: FLAN, T0 and the Flan Collection](slides/13_instruction_tuning.html) (9 slides) | Week 7: datasets as instructions, held-out task clusters, scaling to 1,836 tasks, mixing formats; lab L3 |
| [14 Instruction data: Self-Instruct, Alpaca and LIMA](slides/14_instruction_data.html) (9 slides) | Week 7: model-written instructions, a 7B chat model for under $600, 1,000 curated examples; lab L3 |
| [15 An open post-training recipe end to end: Tülu 3](slides/15_tulu3.html) (10 slides) | Week 7: evaluation and decontamination, SFT data ablations, the loss mask, packing and loss averaging; lab L3 |
| **Part VI. Parameter-efficient tuning** | |
| [16 Adapters, prefix tuning and LoRA](slides/16_adapters_lora.html) (9 slides) | Week 8: bottleneck adapters, trained prefixes, low-rank updates and merging, LoRA on GPT-3; lab L4 |
| [17 QLoRA, DoRA, and what LoRA learns and forgets](slides/17_qlora_dora.html) (9 slides) | Week 8: 4-bit NormalFloat and double quantization, magnitude and direction, LoRA against full fine-tuning; lab L4 |
| **Part VII. Reward models and RLHF** | |
| [18 Learning from human preferences](slides/18_human_preferences.html) (10 slides) | Week 9: reward models from pairwise choices, the Bradley-Terry loss, the KL penalty, summarization from feedback; lab L5 |
| [19 PPO and InstructGPT](slides/19_ppo_instructgpt.html) (10 slides) | Week 9: GAE, the clipped objective, four models in memory, SFT then reward model then PPO, the alignment tax; lab L5 |
| [20 RLHF at scale: Anthropic HH, Llama 2-Chat and overoptimization](slides/20_rlhf_at_scale.html) (10 slides) | Week 10: online rounds, helpfulness and safety reward models, rejection sampling, the gold-reward peak; lab L5, with optional L7 rollout/learner probability contracts |
| [21 AI feedback: Constitutional AI and RLAIF](slides/21_constitutional_ai_rlaif.html) (9 slides) | Week 10: critique and revision, AI preference labels, RLAIF against RLHF, what makes a good AI labeler; lab L5 |
| **Part VIII. Direct preference methods** | |
| [22 Direct Preference Optimization](slides/22_dpo.html) (9 slides) | Week 11: the closed-form RLHF optimum, the implicit reward, the DPO loss and its gradient; lab L6 |
| [23 DPO variants: IPO, KTO, ORPO and SimPO](slides/23_dpo_variants.html) (9 slides) | Week 11: a bounded target gap, unpaired feedback, no reference model, length-normalized rewards with a margin; lab L6 |
| [24 Online and iterative preference learning; DPO against PPO](slides/24_online_preference.html) (9 slides) | Week 11: self-rewarding models, why DPO can leave the reference's support, what matters most between data, algorithm, reward model and prompts; lab L6 |
| **Part IX. RL for reasoning** | |
| [25 Verifiers and process rewards](slides/25_verifiers_process_rewards.html) (9 slides) | Week 12: GSM8K verifiers, STaR self-training, outcome against process reward models, automatic step labels; lab L7 |
| [26 GRPO and REINFORCE baselines: DeepSeekMath and RLOO](slides/26_grpo_rloo.html) (9 slides) | Week 12: group baselines instead of a value model, one frame for SFT to GRPO, leave-one-out REINFORCE against PPO; lab L7 |
| [27 RL with verifiable rewards: DeepSeek-R1, Kimi k1.5 and Tülu 3](slides/27_rlvr_r1.html) (9 slides) | Week 12: rule-based rewards, R1-Zero from a base model, R1's four stages, long-context RL and long-to-short; lab L7 |
| [28 Fixing GRPO and spending test-time compute: DAPO, Dr. GRPO, Snell et al.](slides/28_dapo_drgrpo_test_time.html) (9 slides) | Week 13: Clip-Higher and dynamic sampling, length and difficulty biases, search against a verifier and revisions; frozen three-arm CPU steering study with poor held-out generalization; paper critique 2; dated L7 replay |
| [29 Knowledge distillation: Hinton et al., sequence-level KD, DistilBERT](slides/29_knowledge_distillation.html) (10 slides) | Week 14: soft targets and the temperature, logit matching, distilling whole sequences, a distilled BERT; lab L8 |
| [30 Distilling LLMs: MiniLLM, on-policy distillation, Gemma 2, R1's distilled models](slides/30_distilling_llms.html) (11 slides) | Week 14: forward against reverse KL, distilling on the student's own samples, distillation in pre-training, reasoning by SFT; lab L8 |
| [31 Safety tuning and its attacks: red teaming, Safety-Tuned LLaMAs, fine-tuning attacks, GCG, deliberative alignment](slides/31_safety_tuning_attacks.html) (12 slides) | Week 14: red teaming with a language model, how much safety data, fine-tuning and suffix attacks, reasoning over a written policy |
| [32 Evaluating LLMs: MMLU, HumanEval and pass@k, HELM, MT-Bench and Chatbot Arena, contamination](slides/32_evaluating_llms.html) (12 slides) | Week 15: multiple choice, unit tests and pass@k, holistic metrics, LLM judges and their biases, Bradley-Terry ratings, a permutation test for contamination; lab L9 |
| [33 Capstone: plan a training run from base model to chat and reasoning model](slides/33_capstone.html) (10 slides) | Week 15: the brief, the budget with lab L0, data, systems, optimizer, post-training stages and evaluation gates; capstone presentations |

## Repository layout

```text
llm-training-course/
├── labs/
│   ├── L0_training_budget/
│   │   ├── README.md
│   │   ├── budget.py                # FLOPs, days, ZeRO and activation memory, pipeline bubbles
│   │   └── test_budget.py
│   ├── L1_pretraining_loop/
│   │   ├── README.md
│   │   ├── model.py                 # Tiny decoder with optional QK-norm and z-loss
│   │   ├── optim.py                 # AdamW and Muon written out step by step
│   │   ├── schedules.py             # Constant, warm-up + cosine, WSD
│   │   ├── remaining_table_replay.py # Frozen 1500-step/high-LR replay
│   │   ├── remaining_table_protocol.json
│   │   ├── test_remaining_table_replay.py
│   │   ├── remaining_table_artifacts/
│   │   │   ├── driver_timing.json
│   │   │   ├── summary.json
│   │   │   ├── torch215-high-adamw-constant-qk-z-s0.json
│   │   │   ├── torch215-high-adamw-constant-qk-z-s0.log
│   │   │   ├── torch215-high-adamw-constant-qk-z-s1.json
│   │   │   ├── torch215-high-adamw-constant-qk-z-s1.log
│   │   │   ├── torch215-high-adamw-constant-qk-z-s2.json
│   │   │   ├── torch215-high-adamw-constant-qk-z-s2.log
│   │   │   ├── torch215-high-adamw-constant-s0.json
│   │   │   ├── torch215-high-adamw-constant-s0.log
│   │   │   ├── torch215-high-adamw-constant-s1.json
│   │   │   ├── torch215-high-adamw-constant-s1.log
│   │   │   ├── torch215-high-adamw-constant-s2.json
│   │   │   ├── torch215-high-adamw-constant-s2.log
│   │   │   ├── torch215-long-adamw-constant-s0.json
│   │   │   ├── torch215-long-adamw-constant-s0.log
│   │   │   ├── torch215-long-adamw-constant-s1.json
│   │   │   ├── torch215-long-adamw-constant-s1.log
│   │   │   ├── torch215-long-adamw-constant-s2.json
│   │   │   ├── torch215-long-adamw-constant-s2.log
│   │   │   ├── torch215-long-adamw-cosine-s0.json
│   │   │   ├── torch215-long-adamw-cosine-s0.log
│   │   │   ├── torch215-long-adamw-cosine-s1.json
│   │   │   ├── torch215-long-adamw-cosine-s1.log
│   │   │   ├── torch215-long-adamw-cosine-s2.json
│   │   │   ├── torch215-long-adamw-cosine-s2.log
│   │   │   ├── torch215-long-adamw-wsd-s0.json
│   │   │   ├── torch215-long-adamw-wsd-s0.log
│   │   │   ├── torch215-long-adamw-wsd-s1.json
│   │   │   ├── torch215-long-adamw-wsd-s1.log
│   │   │   ├── torch215-long-adamw-wsd-s2.json
│   │   │   ├── torch215-long-adamw-wsd-s2.log
│   │   │   ├── torch215-long-muon-wsd-s0.json
│   │   │   ├── torch215-long-muon-wsd-s0.log
│   │   │   ├── torch215-long-muon-wsd-s1.json
│   │   │   ├── torch215-long-muon-wsd-s1.log
│   │   │   ├── torch215-long-muon-wsd-s2.json
│   │   │   ├── torch215-long-muon-wsd-s2.log
│   │   │   ├── torch215-tests.log
│   │   │   ├── torch291-high-adamw-constant-qk-z-s0.json
│   │   │   ├── torch291-high-adamw-constant-qk-z-s0.log
│   │   │   ├── torch291-high-adamw-constant-qk-z-s1.json
│   │   │   ├── torch291-high-adamw-constant-qk-z-s1.log
│   │   │   ├── torch291-high-adamw-constant-qk-z-s2.json
│   │   │   ├── torch291-high-adamw-constant-qk-z-s2.log
│   │   │   ├── torch291-high-adamw-constant-s0.json
│   │   │   ├── torch291-high-adamw-constant-s0.log
│   │   │   ├── torch291-high-adamw-constant-s1.json
│   │   │   ├── torch291-high-adamw-constant-s1.log
│   │   │   ├── torch291-high-adamw-constant-s2.json
│   │   │   ├── torch291-high-adamw-constant-s2.log
│   │   │   ├── torch291-long-adamw-constant-s0.json
│   │   │   ├── torch291-long-adamw-constant-s0.log
│   │   │   ├── torch291-long-adamw-constant-s1.json
│   │   │   ├── torch291-long-adamw-constant-s1.log
│   │   │   ├── torch291-long-adamw-constant-s2.json
│   │   │   ├── torch291-long-adamw-constant-s2.log
│   │   │   ├── torch291-long-adamw-cosine-s0.json
│   │   │   ├── torch291-long-adamw-cosine-s0.log
│   │   │   ├── torch291-long-adamw-cosine-s1.json
│   │   │   ├── torch291-long-adamw-cosine-s1.log
│   │   │   ├── torch291-long-adamw-cosine-s2.json
│   │   │   ├── torch291-long-adamw-cosine-s2.log
│   │   │   ├── torch291-long-adamw-wsd-s0.json
│   │   │   ├── torch291-long-adamw-wsd-s0.log
│   │   │   ├── torch291-long-adamw-wsd-s1.json
│   │   │   ├── torch291-long-adamw-wsd-s1.log
│   │   │   ├── torch291-long-adamw-wsd-s2.json
│   │   │   ├── torch291-long-adamw-wsd-s2.log
│   │   │   ├── torch291-long-muon-wsd-s0.json
│   │   │   ├── torch291-long-muon-wsd-s0.log
│   │   │   ├── torch291-long-muon-wsd-s1.json
│   │   │   ├── torch291-long-muon-wsd-s1.log
│   │   │   ├── torch291-long-muon-wsd-s2.json
│   │   │   ├── torch291-long-muon-wsd-s2.log
│   │   │   ├── torch291-tests.log
│   │   │   ├── verification.json
│   │   ├── test_pretraining.py
│   │   ├── table_replay.py          # Optional frozen 600-step replay worker/collector
│   │   ├── table_replay_protocol.json
│   │   ├── test_table_replay.py
│   │   ├── table_replay_artifacts/
│   │   │   ├── driver_timing.json
│   │   │   ├── summary.json
│   │   │   ├── torch215-adamw-constant-s0.json
│   │   │   ├── torch215-adamw-constant-s0.log
│   │   │   ├── torch215-adamw-constant-s1.json
│   │   │   ├── torch215-adamw-constant-s1.log
│   │   │   ├── torch215-adamw-constant-s2.json
│   │   │   ├── torch215-adamw-constant-s2.log
│   │   │   ├── torch215-adamw-cosine-s0.json
│   │   │   ├── torch215-adamw-cosine-s0.log
│   │   │   ├── torch215-adamw-cosine-s1.json
│   │   │   ├── torch215-adamw-cosine-s1.log
│   │   │   ├── torch215-adamw-cosine-s2.json
│   │   │   ├── torch215-adamw-cosine-s2.log
│   │   │   ├── torch215-adamw-wsd-s0.json
│   │   │   ├── torch215-adamw-wsd-s0.log
│   │   │   ├── torch215-adamw-wsd-s1.json
│   │   │   ├── torch215-adamw-wsd-s1.log
│   │   │   ├── torch215-adamw-wsd-s2.json
│   │   │   ├── torch215-adamw-wsd-s2.log
│   │   │   ├── torch215-muon-wsd-s0.json
│   │   │   ├── torch215-muon-wsd-s0.log
│   │   │   ├── torch215-muon-wsd-s1.json
│   │   │   ├── torch215-muon-wsd-s1.log
│   │   │   ├── torch215-muon-wsd-s2.json
│   │   │   ├── torch215-muon-wsd-s2.log
│   │   │   ├── torch215-tests.log
│   │   │   ├── torch291-adamw-constant-s0.json
│   │   │   ├── torch291-adamw-constant-s0.log
│   │   │   ├── torch291-adamw-constant-s1.json
│   │   │   ├── torch291-adamw-constant-s1.log
│   │   │   ├── torch291-adamw-constant-s2.json
│   │   │   ├── torch291-adamw-constant-s2.log
│   │   │   ├── torch291-adamw-cosine-s0.json
│   │   │   ├── torch291-adamw-cosine-s0.log
│   │   │   ├── torch291-adamw-cosine-s1.json
│   │   │   ├── torch291-adamw-cosine-s1.log
│   │   │   ├── torch291-adamw-cosine-s2.json
│   │   │   ├── torch291-adamw-cosine-s2.log
│   │   │   ├── torch291-adamw-wsd-s0.json
│   │   │   ├── torch291-adamw-wsd-s0.log
│   │   │   ├── torch291-adamw-wsd-s1.json
│   │   │   ├── torch291-adamw-wsd-s1.log
│   │   │   ├── torch291-adamw-wsd-s2.json
│   │   │   ├── torch291-adamw-wsd-s2.log
│   │   │   ├── torch291-muon-wsd-s0.json
│   │   │   ├── torch291-muon-wsd-s0.log
│   │   │   ├── torch291-muon-wsd-s1.json
│   │   │   ├── torch291-muon-wsd-s1.log
│   │   │   ├── torch291-muon-wsd-s2.json
│   │   │   ├── torch291-muon-wsd-s2.log
│   │   │   ├── torch291-tests.log
│   │   │   ├── verification.json
│   │   └── train.py                 # Same data, budget and seeds across optimizers and schedules
│   ├── L2_data_pipeline/
│   │   ├── README.md
│   │   ├── corpus.py                # Synthetic labeled crawl: prose, boilerplate, duplicates, spam
│   │   ├── dedup.py                 # Normalized exact hashing, MinHash, LSH bands
│   │   ├── mixture.py               # Mixture sampling, epochs per domain, value of repeated tokens
│   │   ├── pipeline.py              # Rules, dedup and classifier stages with a funnel by document type
│   │   ├── quality.py               # FineWeb line rules and a bigram naive Bayes classifier
│   │   └── test_data_pipeline.py
│   ├── L3_sft_packing/
│   │   ├── README.md
│   │   ├── chat.py                  # Chat template with a loss mask; synthetic instruction tasks
│   │   ├── model.py                 # Tiny decoder taking positions and an attention mask; masked loss
│   │   ├── packing.py               # Padded and packed batches, block-diagonal causal mask
│   │   ├── sft.py                   # Padded, packed, all-token and naive-packing runs compared
│   │   └── test_sft.py
│   ├── L4_lora_nf4/
│   │   ├── README.md
│   │   ├── lora.py                  # LoRA layer with hand-written gradients, merging, rank-r fits
│   │   ├── nf4.py                   # NF4 and Int4 code books, block-wise and double quantization
│   │   └── test_lora_nf4.py
│   ├── L5_reward_ppo/
│   │   ├── README.md
│   │   ├── preferences.py           # Toy responses, gold reward, Bradley-Terry labels and reward model
│   │   ├── ppo.py                   # Clipped objective, GAE, PPO with a KL penalty on a tilted policy
│   │   ├── rlhf.py                  # Reward model, then PPO at several KL weights: proxy against gold
│   │   └── test_rlhf.py
│   ├── L6_dpo/
│   │   ├── README.md
│   │   ├── losses.py                # DPO, IPO and SimPO losses with gradients from log-probabilities
│   │   ├── bandit.py                # Softmax policy on exact pair expectations; closed-form RLHF optimum
│   │   └── test_dpo.py
│   ├── L7_grpo/
│   │   ├── README.md
│   │   ├── task.py                  # Toy addition prompts, filler tokens, rule-based reward
│   │   ├── policy.py                # Tiny autoregressive policy: masked log-probs and sampling
│   │   ├── demo_replay.py           # Optional unchanged default-demo replay
│   │   ├── demo_replay_protocol.json
│   │   ├── test_demo_replay.py
│   │   ├── demo_replay_artifacts/
│   │   │   ├── driver_timing.json
│   │   │   ├── summary.json
│   │   │   ├── torch215-s0.json
│   │   │   ├── torch215-s0.log
│   │   │   ├── torch215-s1.json
│   │   │   ├── torch215-s1.log
│   │   │   ├── torch215-s2.json
│   │   │   ├── torch215-s2.log
│   │   │   ├── torch215-tests.log
│   │   │   ├── torch291-s0.json
│   │   │   ├── torch291-s0.log
│   │   │   ├── torch291-s1.json
│   │   │   ├── torch291-s1.log
│   │   │   ├── torch291-s2.json
│   │   │   ├── torch291-s2.log
│   │   │   ├── torch291-tests.log
│   │   │   ├── verification.json
│   │   ├── grpo.py                  # Group advantages, GRPO and Dr. GRPO losses, SFT warm-up, RL loop
│   │   ├── test_grpo.py
│   │   ├── rollout_consistency.py   # Observed sampler / learner log-probability contracts
│   │   ├── test_rollout_consistency.py
│   │   ├── rollout_consistency_report.json
│   │   ├── coverage_ablation.py     # Fixed-split SFT-coverage × reward controls and strict evaluation
│   │   ├── test_coverage.py         # Split, oracle, shaping-attack, pass@k and trace checks
│   │   ├── coverage_reference.json  # All twelve CPU runs, per-step ledger, configuration and hashes
│   │   ├── steering_ablation.py
│   │   ├── steering_protocol.json
│   │   ├── test_steering.py
│   │   └── steering_runs/
│   │       ├── seed11-learned/
│   │       │   ├── final.pt
│   │       │   ├── train.json
│   │       │   └── evaluation.json
│   │       ├── seed11-none/
│   │       │   ├── final.pt
│   │       │   ├── train.json
│   │       │   └── evaluation.json
│   │       ├── seed11-random/
│   │       │   ├── final.pt
│   │       │   ├── train.json
│   │       │   └── evaluation.json
│   │       ├── seed23-learned/
│   │       │   ├── final.pt
│   │       │   ├── train.json
│   │       │   └── evaluation.json
│   │       ├── seed23-none/
│   │       │   ├── final.pt
│   │       │   ├── train.json
│   │       │   └── evaluation.json
│   │       ├── seed23-random/
│   │       │   ├── final.pt
│   │       │   ├── train.json
│   │       │   └── evaluation.json
│   │       ├── seed37-learned/
│   │       │   ├── final.pt
│   │       │   ├── train.json
│   │       │   └── evaluation.json
│   │       ├── seed37-none/
│   │       │   ├── final.pt
│   │       │   ├── train.json
│   │       │   └── evaluation.json
│   │       └── seed37-random/
│   │           ├── final.pt
│   │           ├── train.json
│   │           └── evaluation.json
│   ├── L8_distillation/
│   │   ├── README.md
│   │   ├── kd.py                    # Soft targets at a temperature, the T² factor, logit matching
│   │   ├── modes.py                 # Forward and reverse KL on a two-mode teacher; on-policy gradient
│   │   └── test_kd.py
│   ├── L9_evaluation/
│   │   ├── README.md
│   │   ├── passk.py                 # Unbiased pass@k, brute-force check, the biased plug-in
│   │   ├── ratings.py               # Bradley-Terry by Newton's method against online Elo; bootstrap
│   │   ├── contamination.py         # n-gram overlap and the example-order permutation test
│   │   └── test_eval.py
│   ├── cpu_qualification.py         # Fresh-worker CPU suite evidence
│   ├── check_cpu_qualification_controls.py
│   ├── requirements-cpu-macos-arm64-py312.lock
│   └── README.md                    # Lab index
├── references/
│   ├── reviews/
│   │   ├── 2026-12-26-ppo-clip-directions/
│   │   │   ├── README.md
│   │   │   ├── before.png
│   │   │   └── after.png
│   │   ├── 2026-12-23-distillation-entropy/
│   │   │   ├── README.md
│   │   │   ├── before.png
│   │   │   └── after.png
│   │   ├── 2026-12-20-normalized-dedup/
│   │   │   ├── README.md
│   │   │   ├── before.png
│   │   │   └── after.png
│   │   ├── 2026-12-17-lora-first-step/
│   │   │   ├── README.md
│   │   │   ├── before.png
│   │   │   └── after.png
│   │   ├── 2026-12-14-dpo-margin/
│   │   │   ├── README.md
│   │   │   ├── before.png
│   │   │   └── after.png
│   │   ├── 2026-12-10-token-weighting/
│   │   │   ├── README.md
│   │   │   ├── before.png
│   │   │   └── after.png
│   │   └── 2026-12-07-state-budget/
│   │       ├── README.md
│   │       ├── before.png
│   │       └── after.png
│   ├── steering_ablation_2026_11.md
│   ├── steering_ablation_summary_2026_11.json
│   ├── steering_checkpoint_manifest_2026_11.json
│   ├── l7_demo_replay_2026_11.md
│   ├── l1_remaining_tables_2026_11.md
│   ├── l1_table_replay_2026_11.md
│   ├── tested_cpu_lock_2026_11.md
│   ├── cpu_lock_artifacts_2026_11.json
│   ├── cpu_lock_manifest_2026_11.json
│   ├── cpu_lock_runner_controls_2026_11.json
│   ├── cpu_lock_installer_controls_2026_11.json
│   ├── cpu_lock_logs_2026_11/
│   │   ├── L0_training_budget.txt
│   │   ├── L1_pretraining_loop.txt
│   │   ├── L2_data_pipeline.txt
│   │   ├── L3_sft_packing.txt
│   │   ├── L4_lora_nf4.txt
│   │   ├── L5_reward_ppo.txt
│   │   ├── L6_dpo.txt
│   │   ├── L7_grpo.txt
│   │   ├── L8_distillation.txt
│   │   ├── L9_evaluation.txt
│   │   ├── download.txt
│   │   ├── install.txt
│   │   └── pip-check.txt
│   ├── cpu_environment_evidence_2026_11.md
│   ├── cpu_lane_manifest_2026_11.json
│   ├── research_audit_2026_11.md
│   ├── rollout_consistency_2026_11.md
│   ├── verl_reading_manifest_2026_11.json
│   └── bibliography.md              # Every paper, grouped by deck; sources checked 2026-11-06
├── slides/
│   ├── 00_course_map.html           # Course map deck
│   ├── 01_training_loop.html
│   ├── 02_batch_size_mup.html
│   ├── 03_training_stability.html
│   ├── 04_muon.html
│   ├── 05_web_corpora.html
│   ├── 06_dedup_quality.html
│   ├── 07_mixtures_repetition.html
│   ├── 08_code_math_synthetic.html
│   ├── 09_parallelism.html
│   ├── 10_low_precision.html
│   ├── 11_long_context.html
│   ├── 12_continual_pretraining.html
│   ├── 13_instruction_tuning.html
│   ├── 14_instruction_data.html
│   ├── 15_tulu3.html
│   ├── 16_adapters_lora.html
│   ├── 17_qlora_dora.html
│   ├── 18_human_preferences.html
│   ├── 19_ppo_instructgpt.html
│   ├── 20_rlhf_at_scale.html
│   ├── 21_constitutional_ai_rlaif.html
│   ├── 22_dpo.html
│   ├── 23_dpo_variants.html
│   ├── 24_online_preference.html
│   ├── 25_verifiers_process_rewards.html
│   ├── 26_grpo_rloo.html
│   ├── 27_rlvr_r1.html
│   ├── 28_dapo_drgrpo_test_time.html
│   ├── 29_knowledge_distillation.html
│   ├── 30_distilling_llms.html
│   ├── 31_safety_tuning_attacks.html
│   ├── 32_evaluating_llms.html
│   └── 33_capstone.html
├── LICENSE                          # Apache-2.0
├── README.md                        # This file
└── SYLLABUS.md                      # Parts, decks, weekly plan, labs and assessment
```

## License

Apache-2.0, see [LICENSE](LICENSE).
