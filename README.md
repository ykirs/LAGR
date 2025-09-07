#  LAGR

Official PyTorch implementation of LAGR: Compensate layer pruning with adaptive gated residuals for efficient compression
      
## Table of contents

* [Abstract](#abstract)
* [Results](#Results)
* [Installation](#installation)
* [Usage](#Usage)


## Abstract

Although large language models (LLMs) display impressive capabilities over a wide range of tasks, their growing scale presents significant challenges for deployment in resource-constrained environments. Structured pruning, particularly layer removal, while effective in reducing memory and latency, often introduces representation mismatches at the pruned boundaries, leading to severe performance degradation that necessitates costly retraining. To overcome this limitation, we propose LAGR (Layer-pruning with Adaptive Gated Residuals), a novel lightweight framework that prunes redundant layers while explicitly compensating for the resulting information loss. LAGR identifies and prunes redundant layers based on hidden-state similarity, then introduces learnable gated residual bridges around the pruned segments. These bridges effectively restore lost cross-layer information by aligning representations. Experiments across multiple LLM families and benchmarks show that LAGR consistently outperforms representative structured pruning methods, achieving 90\% of the original model's performance under 20\% compression. Moreover, LAGR achieves recovery performance approaching full LoRA and is complementary to weight-adaptation methods such as LoRA, yielding further gains when combined.


## Installation 
--- 
Installation instructions can be found in [INSTALL.md](INSTALL.md).



## Usage

### Pruning and Evaluation

To prune layers and evaluate the model performance:

```bash
python lagr.py \
--model_name meta-llama/Llama-2-7b-hf \
--auto_select \
--angular \
--num_prune_layers 7 \
--evaluate \
--eval_ppl wikitext2,ptb \
--batch_size 2
```

### Run LoRA

To run LoRA :

```bash
python lora.py
```

### Efficiency Testing

To perform efficiency test:

```bash
python time_func.py
```

### Acknowledgement
The repository is build upon the [SLEB](https://github.com/jiwonsong-dev/SLEB), [SliceGPT](https://github.com/microsoft/TransformerCompression) and [LaCo](https://github.com/yangyifei729/LaCo) repositories.