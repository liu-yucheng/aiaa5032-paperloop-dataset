# Copyright (C) 2026 The PaperLoop Team. Released under the GNU AGPL 3.0 License.
# GNU AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt.

"""Build one PaperLoop evaluation file for each paper in the dataset.

The script reads the paper metadata from this file, downloads the original PaperBench rubrics
into a cache, and writes `dataset/rubrics/<paperId>.json`. The output follows `evals_design.md`.

Run `python tools/build_evals.py` from the repository root.
Run `python tools/build_evals.py --check` to validate the written files without a rewrite.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import urllib.request
from typing import Any, Iterable

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parent.parent
PAPER_DIRECTORY = REPOSITORY_ROOT / "dataset" / "papers"
EVALUATION_DIRECTORY = REPOSITORY_ROOT / "dataset" / "rubrics"
CACHE_DIRECTORY = REPOSITORY_ROOT / ".cache" / "paperbench"
PAPERBENCH_BASE_URL = (
    "https://raw.githubusercontent.com/openai/frontier-evals/main/project/paperbench/data/papers"
)
REPRODUCEBENCH_SOURCE_URL = "https://github.com/AI9Stars/AutoReproduce"
RETRIEVED_AT = "2026-11-29"

ASPECT_IDS = ("completion", "correctness", "depth", "presentation", "reproducibility")
ASPECT_WEIGHTS = {
    "completion": 0.2,
    "correctness": 0.2,
    "depth": 0.2,
    "presentation": 0.2,
    "reproducibility": 0.2,
    "weakest": 0.4,
}

ASPECT_DEFINITIONS = {
    "completion": "Every named artifact and behavior exists and works end to end.",
    "correctness": "The recorded evidence supports each claim and each number.",
    "depth": "The deliverable names the gap, the limit, and the reason, not only the outcome.",
    "presentation": "The report, the documentation website, and the assets are complete and readable.",
    "reproducibility": "The commands, the seed, the versions, and the inputs repeat every recorded run.",
}

ASPECT_ANCHORS = {
    "completion": [
        "No required artifact exists.",
        "One artifact exists, but the task does not run.",
        "The main artifact exists and partly runs.",
        "Every required artifact exists and the main behavior runs.",
        "Every required artifact exists and every named behavior runs; one edge case is untested.",
        "Every required artifact exists, every named behavior runs end to end, and a test proves it.",
    ],
    "correctness": [
        "No claim has evidence.",
        "One claim has evidence and most claims are unsupported.",
        "Some claims have evidence and a key number is unsupported.",
        "Each main claim has evidence and one minor claim is unsupported.",
        "Each claim has evidence and one parity check is missing.",
        "Each claim has a test, a parity check, or a recorded output that supports it.",
    ],
    "depth": [
        "The deliverable reports no analysis.",
        "The deliverable restates the outcome only.",
        "The deliverable names the outcome and one gap.",
        "The deliverable names the gap, the limit, and one reason.",
        "The deliverable compares the result with the paper and names the gap and the limit.",
        "The deliverable names the gap, the limit, the reason, and one test that separates them.",
    ],
    "presentation": [
        "No report or documentation exists.",
        "The report or the documentation exists but is unreadable.",
        "The report renders, but an asset or a section is missing.",
        "The report and the documentation render with one missing asset or one inconsistent label.",
        "The report, the documentation, and the assets are complete; one caption is weak.",
        "The report, the documentation, and the assets are complete, readable, and consistent.",
    ],
    "reproducibility": [
        "No command repeats the run.",
        "A command exists but no seed or version is recorded.",
        "A command and a seed exist, but one input or version is missing.",
        "A command, a seed, and the versions exist, but one manual step is hidden.",
        "The commands, the seed, the versions, and the inputs repeat the run; one step is undocumented.",
        "The commands, the seed, the versions, and the inputs repeat every run without a hidden step.",
    ],
}

TASK_DEFINITIONS = [
    {
        "task": 1,
        "stage": "runtime_setup",
        "title": "Runtime setup",
        "product": "The original code runs at the minimal scale with a recorded environment.",
    },
    {
        "task": 2,
        "stage": "reproduction_code",
        "title": "Reproduction code",
        "product": "The reproduction library, its documentation website, and its recorded runs.",
    },
    {
        "task": 3,
        "stage": "reproduction_report",
        "title": "Reproduction report and exploration",
        "product": "The reproduction report, the exploration record, and the report assets.",
    },
    {
        "task": 4,
        "stage": "innovation_code",
        "title": "Innovation code",
        "product": "The innovation library, its stated hypothesis, and its recorded runs.",
    },
    {
        "task": 5,
        "stage": "innovation_report",
        "title": "Innovation report",
        "product": "The innovation report and its report assets.",
    },
]

# One record for each paper. The record holds the identity, the benchmark link, and the
# paper-specific innovation direction. A ReproduceBench record also holds the five key points.
PAPERS: dict[str, dict[str, Any]] = {
    "2021_Desai-Etal_TimeVAE": {
        "title": "TimeVAE: A Variational Auto-Encoder for Multivariate Time Series Generation",
        "year": 2021,
        "firstAuthor": "Abhyuday Desai",
        "authors": ["Abhyuday Desai", "Cynthia Freeman", "Ian Beaver"],
        "benchmark": "ReproduceBench",
        "benchmarkId": "timevae",
        "task": "sine 20 percent",
        "metric": "predictor score",
        "metricDirection": "lower",
        "referenceValue": 0.2083,
        "innovationDirection": (
            "Add conditional generation for a held-out regime and test whether the condition "
            "improves the downstream predictor score on the sine series."
        ),
        "keyPoints": [
            ("The model is a variational auto-encoder for multivariate time series.", "Methods"),
            (
                "The base architecture decodes a latent vector into trend and seasonality "
                "components on a polynomial and seasonal basis.",
                "Base TimeVAE Architecture",
            ),
            (
                "The interpretable objective adds trend and seasonality regularizers to the "
                "evidence lower bound.",
                "Interpretable TimeVAE",
            ),
            (
                "The latent size, the hidden sizes, and the trend and seasonality degrees are "
                "the reported hyperparameters.",
                "Experiments",
            ),
            (
                "Training minimizes the evidence lower bound with a reconstruction term and a "
                "Kullback-Leibler term on the sine series at 20 percent of the data.",
                "VAE Loss Function",
            ),
        ],
    },
    "2021_Wang-Derr_Tree-Decomposed-GNN": {
        "title": "Tree Decomposed Graph Neural Network",
        "year": 2021,
        "firstAuthor": "Yu Wang",
        "authors": ["Yu Wang", "Tyler Derr"],
        "benchmark": "ReproduceBench",
        "benchmarkId": "tdgnn",
        "task": "Citeseer full_supervised random_split",
        "metric": "accuracy",
        "metricDirection": "higher",
        "referenceValue": 0.7651,
        "innovationDirection": (
            "Replace the fixed graph diffusion with a learned per-layer propagation weight and "
            "test the accuracy on heterophily networks."
        ),
        "keyPoints": [
            (
                "Tree decomposition separates the neighborhoods of different layers to reduce "
                "feature smoothing.",
                "Tree Decomposition",
            ),
            (
                "Graph diffusion characterizes the multi-hop dependency inside the tree "
                "formulation.",
                "Multi-hop dependency",
            ),
            (
                "The tree decomposed graph neural network aggregates the tree branches with "
                "learnable weights.",
                "Tree Decomposed Graph Neural Network",
            ),
            (
                "The diffusion steps, the tree depth, the hidden size, and the dropout rate are "
                "the reported hyperparameters.",
                "Parameter Analysis",
            ),
            (
                "Training uses the full-supervised Citeseer random split and reports accuracy.",
                "Experiments",
            ),
        ],
    },
    "2022_Cao-Etal_Swin-Unet": {
        "title": "Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation",
        "year": 2022,
        "firstAuthor": "Hu Cao",
        "authors": [
            "Hu Cao",
            "Yueyue Wang",
            "Joy Chen",
            "Dongsheng Jiang",
            "Xiaopeng Zhang",
            "Qi Tian",
            "Manning Wang",
        ],
        "benchmark": "ReproduceBench",
        "benchmarkId": "swinunet",
        "task": "Synapse",
        "metric": "mean Dice",
        "metricDirection": "higher",
        "referenceValue": 0.7309,
        "innovationDirection": (
            "Add a frequency-aware decoder branch and test the boundary Dice score on the "
            "Synapse multi-organ set."
        ),
        "keyPoints": [
            (
                "The model is a pure Swin Transformer U-shaped encoder-decoder with shifted "
                "windows.",
                "Architecture overview",
            ),
            (
                "Patch merging in the encoder and patch expanding in the decoder give a factor "
                "of four down-sampling and up-sampling.",
                "Patch merging layer",
            ),
            (
                "Skip connections join each encoder stage to the symmetric decoder stage.",
                "Skip connection",
            ),
            (
                "The input size, the patch size, the window size, the embedding size, the "
                "depths, and the head counts are the reported hyperparameters.",
                "Implementation details",
            ),
            (
                "Training uses the Synapse set with a cross-entropy and Dice loss and reports "
                "the mean Dice score.",
                "Implementation details",
            ),
        ],
    },
    "2022_Gao-Etal_SimVP": {
        "title": "SimVP: Simpler yet Better Video Prediction",
        "year": 2022,
        "firstAuthor": "Zhangyang Gao",
        "authors": ["Zhangyang Gao", "Cheng Tan", "Lirong Wu", "Stan Z. Li"],
        "benchmark": "ReproduceBench",
        "benchmarkId": "simvp",
        "task": "MovingMNIST",
        "metric": "MSE",
        "metricDirection": "lower",
        "referenceValue": 26.19,
        "innovationDirection": (
            "Replace the Inception translator with a gated temporal mixer and test the "
            "MovingMNIST error at an equal training budget."
        ),
        "keyPoints": [
            (
                "The model is a convolutional encoder-translator-decoder built only from "
                "convolution layers.",
                "Global structure",
            ),
            (
                "The translator uses several Inception modules to learn the temporal "
                "evolution in the latent space.",
                "Translator",
            ),
            (
                "Training minimizes the mean squared error end to end without an additional "
                "trick or a complicated strategy.",
                "Abstract",
            ),
            (
                "The hidden channels, the translator depth, the kernel size, and the patch size "
                "are the reported hyperparameters.",
                "Architecture",
            ),
            (
                "Training uses MovingMNIST and reports the mean squared error.",
                "Datasets",
            ),
        ],
    },
    "2022_Zhao-Etal_Decoupled-Knowledge-Distillation": {
        "title": "Decoupled Knowledge Distillation",
        "year": 2022,
        "firstAuthor": "Borui Zhao",
        "authors": ["Borui Zhao", "Quan Cui", "Renjie Song", "Yiyu Qiu", "Jiajun Liang"],
        "benchmark": "ReproduceBench",
        "benchmarkId": "dkd",
        "task": "CIFAR100 teacher resnet32x4 student resnet8x4",
        "metric": "accuracy",
        "metricDirection": "higher",
        "referenceValue": 74.56,
        "innovationDirection": (
            "Predict the two loss weights from the teacher confidence per sample and test the "
            "CIFAR-100 accuracy of the student."
        ),
        "keyPoints": [
            (
                "The method reformulates the classical knowledge distillation loss into the "
                "target class part and the non-target class part.",
                "Reformulating KD",
            ),
            (
                "Target class knowledge distillation is a binary distillation on the target "
                "class.",
                "TCKD",
            ),
            (
                "Non-target class knowledge distillation uses a constant weight instead of the "
                "teacher confidence.",
                "NCKD",
            ),
            (
                "The weights alpha and beta and the temperature are the reported "
                "hyperparameters.",
                "DKD",
            ),
            (
                "Training uses CIFAR-100 with a ResNet32x4 teacher and a ResNet8x4 student and "
                "reports accuracy.",
                "Experiments",
            ),
        ],
    },
    "2023_Chen-Etal_Dual-Aggregation-Transformer": {
        "title": "Dual Aggregation Transformer for Image Super-Resolution",
        "year": 2023,
        "firstAuthor": "Zheng Chen",
        "authors": [
            "Zheng Chen",
            "Yulun Zhang",
            "Jinjin Gu",
            "Linghe Kong",
            "Xiaokang Yang",
            "Fisher Yu",
        ],
        "benchmark": "ReproduceBench",
        "benchmarkId": "dat",
        "task": "Train DF2K Test Set5",
        "metric": "PSNR",
        "metricDirection": "higher",
        "referenceValue": 38.48,
        "innovationDirection": (
            "Add a cross-scale attention router and test the PSNR on Urban100 at the same "
            "parameter count."
        ),
        "keyPoints": [
            (
                "The model alternates spatial self-attention and channel self-attention in "
                "consecutive Transformer blocks.",
                "Abstract",
            ),
            (
                "The adaptive interaction module aggregates the two attention branches inside "
                "one block.",
                "Adaptive Interaction Module",
            ),
            (
                "The spatial-gate feed-forward network adds non-linear spatial information to "
                "the feed-forward path.",
                "Spatial-Gate Feed-Forward Network",
            ),
            (
                "The embedding size, the block count, the head count, and the window size are "
                "the reported hyperparameters.",
                "Implementation Details",
            ),
            (
                "Training uses DF2K, testing uses Set5, and the report states the PSNR.",
                "Experiments",
            ),
        ],
    },
    "2023_Chen-Etal_HumanMAC": {
        "title": "HumanMAC: Masked Motion Completion for Human Motion Prediction",
        "year": 2023,
        "firstAuthor": "Ling-Hao Chen",
        "authors": [
            "Ling-Hao Chen",
            "Jiawei Zhang",
            "Yewen Li",
            "Yiren Pang",
            "Xiaobo Xia",
            "Tongliang Liu",
        ],
        "benchmark": "ReproduceBench",
        "benchmarkId": "humanmac",
        "task": "HumanEva-I",
        "metric": "ADE",
        "metricDirection": "lower",
        "referenceValue": 0.2195,
        "innovationDirection": (
            "Condition the diffusion process on a learned motion prior and test the ADE on "
            "HumanEva-I."
        ),
        "keyPoints": [
            (
                "The framework predicts motion in a masked completion fashion with a motion "
                "diffusion model.",
                "Methods",
            ),
            (
                "The discrete cosine transform encodes the motion sequence and the observed "
                "frames form the mask.",
                "Motion Representation",
            ),
            (
                "The inference stage denoises the masked motion conditioned on the observed "
                "motion.",
                "Inference",
            ),
            (
                "The diffusion step count, the noise schedule, the hidden size, and the layer "
                "count are the reported hyperparameters.",
                "Implementation Details",
            ),
            (
                "Training uses HumanEva-I with one loss in an end-to-end pass and reports ADE.",
                "Experiments",
            ),
        ],
    },
    "2023_Jiang-Etal_Wavelet-Based-Diffusion-Low-Light": {
        "title": "Low-Light Image Enhancement with Wavelet-based Diffusion Models",
        "year": 2023,
        "firstAuthor": "Hai Jiang",
        "authors": [
            "Hai Jiang",
            "Ao Luo",
            "Songchen Han",
            "Haoqiang Fan",
            "Huaicheng Liu",
            "Shuaicheng Liu",
        ],
        "benchmark": "ReproduceBench",
        "benchmarkId": "wcdm",
        "task": "LOLv1",
        "metric": "SSIM",
        "metricDirection": "higher",
        "referenceValue": 0.7938,
        "innovationDirection": (
            "Add an adaptive wavelet level selector and test the SSIM on the LOLv1 set."
        ),
        "keyPoints": [
            (
                "The method is a wavelet-based conditional diffusion model that runs forward "
                "diffusion and denoising during training.",
                "Method",
            ),
            (
                "The discrete wavelet transform splits the low-light image into frequency "
                "sub-bands.",
                "Discrete Wavelet Transformation",
            ),
            (
                "The high-frequency restoration module uses the vertical and horizontal "
                "details to restore fine structure.",
                "High-Frequency Restoration Module",
            ),
            (
                "The diffusion step count, the wavelet level count, the channel count, and the "
                "learning rate are the reported hyperparameters.",
                "Implementation Details",
            ),
            (
                "Training uses LOLv1 and reports SSIM and PSNR.",
                "Experiment",
            ),
        ],
    },
    "2023_Shao-Etal_IEBins": {
        "title": "IEBins: Iterative Elastic Bins for Monocular Depth Estimation",
        "year": 2023,
        "firstAuthor": "Shuwei Shao",
        "authors": [
            "Shuwei Shao",
            "Zhongcai Pei",
            "Xingming Wu",
            "Zhong Liu",
            "Weihai Chen",
            "Zhengguo Li",
        ],
        "benchmark": "ReproduceBench",
        "benchmarkId": "iebins",
        "task": "NYU-Depth-v2",
        "metric": "threshold accuracy delta < 1.25",
        "metricDirection": "higher",
        "referenceValue": 0.8854,
        "innovationDirection": (
            "Predict the elastic bin width with a learned uncertainty head and test the "
            "delta below 1.25 accuracy on NYU-Depth-v2."
        ),
        "keyPoints": [
            (
                "The method refines the depth search range over several stages with iterative "
                "elastic bins.",
                "Methodology",
            ),
            (
                "The elastic target bin adjusts its width from the predicted depth "
                "uncertainty.",
                "Iterative Elastic Bins",
            ),
            (
                "A feature extractor and a GRU-based iterative optimizer form the framework.",
                "Feature Extractor",
            ),
            (
                "The bin count, the stage count, the bin width, and the loss weights are the "
                "reported hyperparameters.",
                "Implementation Details",
            ),
            (
                "Training uses NYU-Depth-v2 with a pixel-wise depth loss and reports the "
                "threshold accuracy.",
                "Experiment",
            ),
        ],
    },
    "2023_Wu-Etal_Latent-Spectral-Models": {
        "title": "Solving High-Dimensional PDEs with Latent Spectral Models",
        "year": 2023,
        "firstAuthor": "Haixu Wu",
        "authors": ["Haixu Wu", "Tengge Hu", "Huakun Luo", "Jianmin Wang", "Mingsheng Long"],
        "benchmark": "ReproduceBench",
        "benchmarkId": "lsm",
        "task": "Darcy",
        "metric": "MSE",
        "metricDirection": "lower",
        "referenceValue": 0.0074,
        "innovationDirection": (
            "Add a physics-informed latent regularizer and test the Darcy relative error."
        ),
        "keyPoints": [
            (
                "An attention-based hierarchical projection network reduces the "
                "high-dimensional field to a compact latent space in linear time.",
                "Method",
            ),
            (
                "A neural spectral block learns multiple basis operators in the latent "
                "space.",
                "Neural Spectral Block",
            ),
            (
                "The latent solver approximates the input-output mapping with convergence "
                "and approximation guarantees.",
                "Method",
            ),
            (
                "The latent size, the mode count, the block count, and the learning rate are "
                "the reported hyperparameters.",
                "Implementation Details",
            ),
            (
                "Training uses the Darcy flow set and reports the mean squared error.",
                "Experiments",
            ),
        ],
    },
    "2024_Cai-Etal_Batch-and-Match": {
        "title": "Batch and match: black-box variational inference with a score-based divergence",
        "year": 2024,
        "firstAuthor": "Diana Cai",
        "authors": [
            "Diana Cai",
            "Chirag Modi",
            "Loucas Pillaud-Vivien",
            "Charles C. Margossian",
            "Robert M. Gower",
            "David M. Blei",
            "Lawrence K. Saul",
        ],
        "benchmark": "PaperBench",
        "benchmarkId": "bam",
        "innovationDirection": (
            "Add a control-variate baseline to the score-based divergence and test the "
            "posterior approximation quality at an equal batch budget."
        ),
    },
    "2024_Cai-Etal_Sample-Specific-Masks": {
        "title": "Sample-specific Masks for Visual Reprogramming-based Prompting",
        "year": 2024,
        "firstAuthor": "Chengyi Cai",
        "authors": ["Chengyi Cai", "Zesheng Ye", "Lei Feng", "Jianzhong Qi", "Feng Liu"],
        "benchmark": "PaperBench",
        "benchmarkId": "sample-specific-masks",
        "innovationDirection": (
            "Add a budgeted mask generator and test the target-task accuracy and the "
            "watermarking accuracy."
        ),
    },
    "2024_Cheng-Etal_RICE": {
        "title": "RICE: Breaking Through the Training Bottlenecks of Reinforcement Learning with Explanation",
        "year": 2024,
        "firstAuthor": "Zelei Cheng",
        "authors": [
            "Zelei Cheng",
            "Xian Wu",
            "Jiahao Yu",
            "Sabrina Yang",
            "Gang Wang",
            "Xinyu Xing",
        ],
        "benchmark": "PaperBench",
        "benchmarkId": "rice",
        "innovationDirection": (
            "Add explanation-guided reward shaping and test the sample efficiency of the "
            "reinforcement learning agent."
        ),
    },
    "2024_Frans-Etal_Functional-Reward-Encodings": {
        "title": "Unsupervised Zero-Shot Reinforcement Learning via Functional Reward Encodings",
        "year": 2024,
        "firstAuthor": "Kevin Frans",
        "authors": ["Kevin Frans", "Seohong Park", "Pieter Abbeel", "Sergey Levine"],
        "benchmark": "PaperBench",
        "benchmarkId": "fre",
        "innovationDirection": (
            "Add a contrastive objective on the reward encodings and test the zero-shot "
            "return on a held-out reward function."
        ),
    },
    "2024_Gloeckler-Etal_All-in-one-Simulation-Based-Inference": {
        "title": "All-in-one simulation-based inference",
        "year": 2024,
        "firstAuthor": "Manuel Gloeckler",
        "authors": [
            "Manuel Gloeckler",
            "Michael Deistler",
            "Christian Weilbach",
            "Frank Wood",
            "Jakob H. Macke",
        ],
        "benchmark": "PaperBench",
        "benchmarkId": "all-in-one",
        "innovationDirection": (
            "Add a modality-adaptive embedding and test the inference quality under a "
            "missing-data condition."
        ),
    },
    "2024_Lee-Etal_Mechanistic-Understanding-DPO": {
        "title": "A Mechanistic Understanding of Alignment Algorithms: A Case Study on DPO and Toxicity",
        "year": 2024,
        "firstAuthor": "Andrew Lee",
        "authors": [
            "Andrew Lee",
            "Xiaoyan Bai",
            "Itamar Pres",
            "Martin Wattenberg",
            "Jonathan K. Kummerfeld",
            "Rada Mihalcea",
        ],
        "benchmark": "PaperBench",
        "benchmarkId": "mechanistic-understanding",
        "innovationDirection": (
            "Add a causal ablation of the toxic direction and test the toxicity reduction at "
            "an equal preference-data budget."
        ),
    },
    "2024_Liu-Etal_iTransformer": {
        "title": "iTransformer: Inverted Transformers Are Effective for Time Series Forecasting",
        "year": 2024,
        "firstAuthor": "Yong Liu",
        "authors": [
            "Yong Liu",
            "Tengge Hu",
            "Haoran Zhang",
            "Haixu Wu",
            "Shiyu Wang",
            "Lintao Ma",
            "Mingsheng Long",
        ],
        "benchmark": "ReproduceBench",
        "benchmarkId": "itransformer",
        "task": "Traffic",
        "metric": "MSE",
        "metricDirection": "lower",
        "referenceValue": 0.4008,
        "innovationDirection": (
            "Add a variate-graph prior to the inverted attention and test the Traffic "
            "forecasting error."
        ),
        "keyPoints": [
            (
                "The model embeds the time points of each variate into one variate token.",
                "Structure Overview",
            ),
            (
                "Attention across variate tokens captures the multivariate correlations.",
                "Inverted Transformer Components",
            ),
            (
                "A feed-forward network on each variate token learns a nonlinear "
                "representation.",
                "Inverted Transformer Components",
            ),
            (
                "The lookback length, the prediction length, the layer count, the head count, "
                "and the model size are the reported hyperparameters.",
                "Experiments",
            ),
            (
                "Training uses the Traffic set and reports the mean squared error and the mean "
                "absolute error.",
                "Experiments",
            ),
        ],
    },
    "2024_Malagon-Etal_Self-Composing-Policies": {
        "title": "Self-Composing Policies for Scalable Continual Reinforcement Learning",
        "year": 2024,
        "firstAuthor": "Mikel Malagon",
        "authors": ["Mikel Malagon", "Josu Ceberio", "Jose A. Lozano"],
        "benchmark": "PaperBench",
        "benchmarkId": "self-composing-policies",
        "innovationDirection": (
            "Add a task-similarity router to the policy composition and test the transfer "
            "return on a longer task sequence."
        ),
    },
    "2024_Niu-Etal_Test-Time-Model-Adaptation": {
        "title": "Test-Time Model Adaptation with Only Forward Passes",
        "year": 2024,
        "firstAuthor": "Shuaicheng Niu",
        "authors": [
            "Shuaicheng Niu",
            "Chunyan Miao",
            "Guohao Chen",
            "Pengcheng Wu",
            "Peilin Zhao",
        ],
        "benchmark": "PaperBench",
        "benchmarkId": "test-time-model-adaptation",
        "innovationDirection": (
            "Add a forward-only entropy gate and test the accuracy on ImageNet-C at a fixed "
            "memory budget."
        ),
    },
    "2024_Rathore-Etal_Challenges-Training-PINNs": {
        "title": "Challenges in Training PINNs: A Loss Landscape Perspective",
        "year": 2024,
        "firstAuthor": "Pratik Rathore",
        "authors": [
            "Pratik Rathore",
            "Weimu Lei",
            "Zachary Frangella",
            "Lu Lu",
            "Madeleine Udell",
        ],
        "benchmark": "PaperBench",
        "benchmarkId": "pinn",
        "innovationDirection": (
            "Add a loss-landscape-aware optimizer and test the partial differential equation "
            "error against the reproduced baseline."
        ),
    },
    "2024_Schlarmann-Etal_Robust-CLIP": {
        "title": (
            "Robust CLIP: Unsupervised Adversarial Fine-Tuning of Vision Embeddings for "
            "Robust Large Vision-Language Models"
        ),
        "year": 2024,
        "firstAuthor": "Christian Schlarmann",
        "authors": [
            "Christian Schlarmann",
            "Naman Deep Singh",
            "Francesco Croce",
            "Matthias Hein",
        ],
        "benchmark": "PaperBench",
        "benchmarkId": "robust-clip",
        "innovationDirection": (
            "Add a text-side adversarial objective and test the zero-shot robust accuracy of "
            "the vision-language model."
        ),
    },
    "2024_Sharrock-Etal_Sequential-Neural-Score-Estimation": {
        "title": (
            "Sequential Neural Score Estimation: Likelihood-Free Inference with Conditional "
            "Score Based Diffusion Models"
        ),
        "year": 2024,
        "firstAuthor": "Louis Sharrock",
        "authors": ["Louis Sharrock", "Jack Simons", "Song Liu", "Mark Beaumont"],
        "benchmark": "PaperBench",
        "benchmarkId": "sequential-neural-score-estimation",
        "innovationDirection": (
            "Add an adaptive diffusion schedule and test the posterior approximation accuracy "
            "at an equal simulation budget."
        ),
    },
    "2024_Shi-Etal_LCA-on-the-Line": {
        "title": "LCA-on-the-Line: Benchmarking Out-of-Distribution Generalization with Class Taxonomies",
        "year": 2024,
        "firstAuthor": "Jia Shi",
        "authors": [
            "Jia Shi",
            "Gautam Gare",
            "Jinjin Tian",
            "Siqi Chai",
            "Zhiqiu Lin",
            "Arun Vasudevan",
            "Di Feng",
            "Francesco Ferroni",
            "Shu Kong",
        ],
        "benchmark": "PaperBench",
        "benchmarkId": "lca-on-the-line",
        "innovationDirection": (
            "Add a taxonomy-aware calibration and test the correlation between the LCA "
            "distance and the out-of-distribution accuracy."
        ),
    },
    "2024_Sun-Etal_BBox-Adapter": {
        "title": "BBOX-ADAPTER: Lightweight Adapting for Black-Box Large Language Models",
        "year": 2024,
        "firstAuthor": "Haotian Sun",
        "authors": ["Haotian Sun", "Yuchen Zhuang", "Wei Wei", "Chao Zhang", "Bo Dai"],
        "benchmark": "PaperBench",
        "benchmarkId": "bbox",
        "innovationDirection": (
            "Add a prompt router to the adapter and test the target-task accuracy with a "
            "black-box language model."
        ),
    },
    "2024_Wang-Etal_Bridging-Data-Gaps-Diffusion": {
        "title": "Bridging Data Gaps in Diffusion Models with Adversarial Noise-Based Transfer Learning",
        "year": 2024,
        "firstAuthor": "Xiyu Wang",
        "authors": [
            "Xiyu Wang",
            "Baijiong Lin",
            "Daochang Liu",
            "Ying-Cong Chen",
            "Chang Xu",
        ],
        "benchmark": "PaperBench",
        "benchmarkId": "bridging-data-gaps",
        "innovationDirection": (
            "Add a noise-schedule transfer rule and test the sample quality under a limited "
            "target dataset."
        ),
    },
    "2024_Wolczyk-Etal_Finetuning-RL-Forgetting": {
        "title": "Fine-tuning Reinforcement Learning Models is Secretly a Forgetting Mitigation Problem",
        "year": 2024,
        "firstAuthor": "Maciej Wolczyk",
        "authors": [
            "Maciej Wolczyk",
            "Bartlomiej Cupial",
            "Mateusz Ostaszewski",
            "Michal Bortkiewicz",
            "Michal Zajac",
            "Razvan Pascanu",
            "Lukasz Kucinski",
            "Piotr Milos",
        ],
        "benchmark": "PaperBench",
        "benchmarkId": "ftrl",
        "innovationDirection": (
            "Add a forgetting-aware replay buffer and test the return on the source task "
            "after fine-tuning on the target task."
        ),
    },
    "2024_Xia-Etal_Refined-Coreset-Selection": {
        "title": "Refined Coreset Selection: Towards Minimal Coreset Size under Model Performance Constraints",
        "year": 2024,
        "firstAuthor": "Xiaobo Xia",
        "authors": [
            "Xiaobo Xia",
            "Jiale Liu",
            "Shaokun Zhang",
            "Qingyun Wu",
            "Hongxin Wei",
            "Tongliang Liu",
        ],
        "benchmark": "PaperBench",
        "benchmarkId": "lbcs",
        "innovationDirection": (
            "Add a learned coreset-size predictor and test the accuracy at the stated "
            "performance constraint."
        ),
    },
    "2024_Zhao-Etal_APT-Adaptive-Pruning-and-Tuning": {
        "title": "APT: Adaptive Pruning and Tuning Pretrained Language Models for Efficient Training and Inference",
        "year": 2024,
        "firstAuthor": "Bowen Zhao",
        "authors": ["Bowen Zhao", "Hannaneh Hajishirzi", "Qingqing Cao"],
        "benchmark": "PaperBench",
        "benchmarkId": "adaptive-pruning",
        "innovationDirection": (
            "Add a layer-wise sparsity scheduler and test the downstream accuracy at an "
            "equal compute budget."
        ),
    },
}


def read_json(file_path: pathlib.Path) -> Any:
    """Read one JSON file with UTF-8 encoding."""
    return json.loads(file_path.read_text(encoding="utf-8"))


def write_json(file_path: pathlib.Path, value: Any) -> None:
    """Write one JSON file with UTF-8 encoding, LF line endings, and a final newline."""
    text = json.dumps(value, ensure_ascii=False, indent=2)
    file_path.write_text(text + "\n", encoding="utf-8", newline="\n")


def walk_leaves(node: dict[str, Any]) -> Iterable[dict[str, Any]]:
    """Yield every leaf of one PaperBench rubric tree."""
    children = node.get("sub_tasks") or []
    if not children:
        yield node
        return
    for child in children:
        yield from walk_leaves(child)


def fetch_paperbench_rubric(benchmark_id: str) -> dict[str, Any]:
    """Return the original PaperBench rubric from the local cache, or download it once."""
    CACHE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIRECTORY / f"{benchmark_id}.json"
    if cache_path.exists():
        return read_json(cache_path)
    url = f"{PAPERBENCH_BASE_URL}/{benchmark_id}/rubric.json"
    with urllib.request.urlopen(url, timeout=120) as response:
        value = json.loads(response.read().decode("utf-8"))
    write_json(cache_path, value)
    return value


def classify_leaf(leaf: dict[str, Any]) -> int:
    """Return the native task number for one PaperBench leaf.

    The mapping uses the benchmark category first. The text only separates an
    environment requirement from a model requirement inside `Code Development`.
    """
    category = leaf.get("task_category")
    fine = (leaf.get("finegrained_task_category") or "").lower()
    text = (leaf.get("requirements") or "").lower()
    environment_words = ("install", "dependency", "dependencies", "cuda", "gpu", "docker")
    if category == "Result Analysis":
        return 3
    if fine == "logging, analysis & presentation":
        return 3
    if fine == "environment & infrastructure setup":
        return 1
    if category == "Code Development" and any(word in text for word in environment_words):
        return 1
    return 2


def summarize_leaves(leaves: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the count, the weight, and the category histogram of one leaf list."""
    categories: dict[str, int] = {}
    finegrained: dict[str, int] = {}
    weight = 0
    for leaf in leaves:
        category = leaf.get("task_category") or "Uncategorized"
        fine = leaf.get("finegrained_task_category") or "Uncategorized"
        categories[category] = categories.get(category, 0) + 1
        finegrained[fine] = finegrained.get(fine, 0) + 1
        weight += int(leaf.get("weight") or 0)
    return {
        "leaf_count": len(leaves),
        "weight": weight,
        "categories": categories,
        "finegrained_categories": finegrained,
    }


def criterion_from_leaf(leaf: dict[str, Any]) -> dict[str, Any]:
    """Return one native criterion from one PaperBench leaf."""
    return {
        "id": leaf.get("id"),
        "text": leaf.get("requirements"),
        "origin": "benchmark",
        "benchmark_category": leaf.get("task_category"),
        "benchmark_finegrained_category": leaf.get("finegrained_task_category"),
        "weight": leaf.get("weight"),
    }


def top_leaves(leaves: list[dict[str, Any]], limit: int = 40) -> list[dict[str, Any]]:
    """Return the highest-weight leaves, with a stable order."""
    ordered = sorted(leaves, key=lambda item: (-int(item.get("weight") or 0), str(item.get("id"))))
    return ordered[:limit]


def derived_criterion(identifier: str, text: str) -> dict[str, Any]:
    """Return one criterion that the dataset derives from a task contract."""
    return {
        "id": identifier,
        "text": text,
        "origin": "derived",
        "benchmark_category": None,
        "benchmark_finegrained_category": None,
        "weight": None,
    }


def common_task_criteria(paper: dict[str, Any], task_number: int) -> list[dict[str, Any]]:
    """Return the derived criteria of one native task for one paper."""
    if task_number == 1:
        return [
            derived_criterion(
                "derived-runtime-1",
                "The original entry script runs at the minimal scale with a recorded environment.",
            ),
            derived_criterion(
                "derived-runtime-2",
                "The environment file pins the tool versions and the source of each dependency.",
            ),
            derived_criterion(
                "derived-runtime-3",
                "The run falls back to the central processing unit when no graphics device is present.",
            ),
        ]
    if task_number == 3:
        metric = paper.get("metric")
        if metric:
            summary = (
                f"The reproduction report states the benchmark target for {metric} and compares "
                "the recorded value with it."
            )
        else:
            summary = (
                "The reproduction report states each recorded value from the rubric and compares "
                "it with the paper."
            )
        return [
            derived_criterion("derived-report-1", summary),
            derived_criterion(
                "derived-report-2",
                "The report names the limit of the reproduction and the reason for each gap.",
            ),
            derived_criterion(
                "derived-report-3",
                "The report embeds every figure and every animation with one numbered caption.",
            ),
            derived_criterion(
                "derived-report-4",
                "The exploration record states whether another round is necessary and why.",
            ),
        ]
    if task_number == 4:
        return [
            derived_criterion(
                "derived-innovation-1",
                "The innovation code states one testable hypothesis that extends the paper method.",
            ),
            derived_criterion(
                "derived-innovation-2",
                f"The innovation code tests this direction: {paper['innovationDirection']}",
            ),
            derived_criterion(
                "derived-innovation-3",
                "The innovation code reuses the reproduction components and records each run.",
            ),
            derived_criterion(
                "derived-innovation-4",
                "The innovation code compares the innovation result with the reproduced baseline.",
            ),
        ]
    if task_number == 5:
        return [
            derived_criterion(
                "derived-innovation-report-1",
                "The innovation report separates the innovation direction from the paper direction.",
            ),
            derived_criterion(
                "derived-innovation-report-2",
                "The innovation report states the hypothesis, the result, and the measured effect.",
            ),
            derived_criterion(
                "derived-innovation-report-3",
                "The innovation report names the limit and the future work of the innovation.",
            ),
            derived_criterion(
                "derived-innovation-report-4",
                "The innovation report embeds every asset with one numbered caption.",
            ),
        ]
    return []


def aspect_block() -> dict[str, Any]:
    """Return the aspect definitions, the anchors, and the weights."""
    return {
        "weights": ASPECT_WEIGHTS,
        "definitions": ASPECT_DEFINITIONS,
        "anchors": {
            aspect: {"%d" % score: text for score, text in enumerate(ASPECT_ANCHORS[aspect])}
            for aspect in ASPECT_IDS
        },
    }


def build_paperbench(paper_id: str, paper: dict[str, Any]) -> dict[str, Any]:
    """Return one evaluation document for one PaperBench paper."""
    raw = fetch_paperbench_rubric(paper["benchmarkId"])
    leaves = list(walk_leaves(raw))
    grouped: dict[int, list[dict[str, Any]]] = {number: [] for number in range(1, 6)}
    for leaf in leaves:
        grouped[classify_leaf(leaf)].append(leaf)

    tasks: list[dict[str, Any]] = []
    evaluation_tasks: list[dict[str, Any]] = []
    for definition in TASK_DEFINITIONS:
        number = definition["task"]
        task_leaves = grouped.get(number, [])
        summary = summarize_leaves(task_leaves)
        criteria = [criterion_from_leaf(leaf) for leaf in top_leaves(task_leaves)]
        criteria.extend(common_task_criteria(paper, number))
        tasks.append(
            {
                **definition,
                "criteria": criteria,
                "criterion_count": len(criteria),
                "benchmark_criterion_count": summary["leaf_count"],
                "benchmark_weight": summary["weight"],
                "benchmark_categories": summary["categories"],
                "evidence": [
                    "original/code/minimal_run.json",
                    "reproduction/code/run_manifest.json",
                    "reproduction/report/report.html",
                    "innovation/code/run_manifest.json",
                    "innovation/report/report.html",
                ],
            }
        )
        total_weight = sum(
            summarize_leaves(grouped.get(other, []))["weight"] for other in range(1, 4)
        )
        evaluation_tasks.append(
            {
                "task": number,
                "target_score": 5.0,
                "target_loss": 0.0,
                "basis": "benchmark-rubric" if summary["leaf_count"] else "task-contract",
                "benchmark_criterion_count": summary["leaf_count"],
                "benchmark_weight": summary["weight"],
                "benchmark_weight_share": (
                    round(summary["weight"] / total_weight, 6) if total_weight else 0.0
                ),
                "benchmark_categories": summary["categories"],
            }
        )

    benchmark_summary = summarize_leaves(leaves)
    document = base_document(paper_id, paper)
    document["source"].update(
        {
            "sourceUrl": (
                f"{PAPERBENCH_BASE_URL}/{paper['benchmarkId']}/rubric.json"
            ),
            "repositoryUrl": (
                "https://github.com/openai/frontier-evals/tree/main/project/paperbench/data/papers/"
                f"{paper['benchmarkId']}"
            ),
            "licenseNote": (
                "The original rubric is sourced from the PaperBench project. No separate license "
                "file was found at retrieval. See the source address for the upstream terms."
            ),
        }
    )
    document["rubric"] = {
        "kind": "paperloop-native",
        "paperloopVersion": "0.17.2",
        "aspects": aspect_block(),
        "taskMapping": {str(item["task"]): item["stage"] for item in TASK_DEFINITIONS},
        "tasks": tasks,
        "benchmark": {
            "format": "paperbench-rubric-v1",
            "requirements": raw.get("requirements"),
            "rubric": raw,
        },
    }
    document["evaluation"] = {
        "kind": "reference",
        "targetLoss": 0.0,
        "tasks": evaluation_tasks,
        "benchmark": {
            "leafCount": benchmark_summary["leaf_count"],
            "weightSum": benchmark_summary["weight"],
            "categories": benchmark_summary["categories"],
            "finegrainedCategories": benchmark_summary["finegrained_categories"],
        },
        "notes": (
            "The target comes from the rubric weight and the task contract. PaperBench does not "
            "publish a per-paper agent grade in its repository."
        ),
    }
    return document


def build_reproducebench(paper_id: str, paper: dict[str, Any]) -> dict[str, Any]:
    """Return one evaluation document for one ReproduceBench paper."""
    key_points = paper["keyPoints"]
    tasks: list[dict[str, Any]] = []
    evaluation_tasks: list[dict[str, Any]] = []

    for definition in TASK_DEFINITIONS:
        number = definition["task"]
        criteria: list[dict[str, Any]] = []
        if number == 2:
            for index, (statement, section) in enumerate(key_points, start=1):
                criterion = derived_criterion(f"reproducebench-key-point-{index}", statement)
                criterion["benchmark_method"] = "reproducebench-key-points"
                criterion["section"] = section
                criteria.append(criterion)
        criteria.extend(common_task_criteria(paper, number))
        tasks.append(
            {
                **definition,
                "criteria": criteria,
                "criterion_count": len(criteria),
                "benchmark_criterion_count": len(key_points) if number == 2 else 0,
                "benchmark_weight": None,
                "benchmark_categories": (
                    {"Method": 3, "Hyperparameters": 1, "Training Setup": 1}
                    if number == 2
                    else {}
                ),
                "evidence": [
                    "original/code/minimal_run.json",
                    "reproduction/code/run_manifest.json",
                    "reproduction/report/report.html",
                    "innovation/code/run_manifest.json",
                    "innovation/report/report.html",
                ],
            }
        )
        basis = "benchmark-metric" if number == 2 else "task-contract"
        evaluation_tasks.append(
            {
                "task": number,
                "target_score": 5.0,
                "target_loss": 0.0,
                "basis": basis,
                "benchmark_criterion_count": len(key_points) if number == 2 else 0,
                "benchmark_weight": None,
                "benchmark_weight_share": 1.0 if number == 2 else 0.0,
                "benchmark_categories": (
                    {"Method": 3, "Hyperparameters": 1, "Training Setup": 1}
                    if number == 2
                    else {}
                ),
            }
        )

    document = base_document(paper_id, paper)
    document["source"].update(
        {
            "sourceUrl": REPRODUCEBENCH_SOURCE_URL,
            "datasetUrl": "https://huggingface.co/datasets/ai9stars/ReproduceBench",
            "licenseNote": (
                "The reference metric and the reference implementation come from the ReproduceBench "
                "project. The dataset card declares no license tag. See the source address for the "
                "upstream terms."
            ),
        }
    )
    document["rubric"] = {
        "kind": "paperloop-native",
        "paperloopVersion": "0.17.2",
        "aspects": aspect_block(),
        "taskMapping": {str(item["task"]): item["stage"] for item in TASK_DEFINITIONS},
        "tasks": tasks,
        "benchmark": {
            "format": "reproducebench-derived-key-points-v1",
            "keyPoints": [
                {
                    "id": f"key-point-{index}",
                    "statement": statement,
                    "section": section,
                    "task": 2,
                }
                for index, (statement, section) in enumerate(key_points, start=1)
            ],
            "note": (
                "ReproduceBench generates five key points at evaluation time. The dataset derives "
                "these five fixed points from the paper and marks them as derived."
            ),
        },
    }
    document["evaluation"] = {
        "kind": "reference",
        "targetLoss": 0.0,
        "tasks": evaluation_tasks,
        "benchmark": {
            "task": paper["task"],
            "metric": paper["metric"],
            "metricDirection": paper["metricDirection"],
            "referenceValue": paper["referenceValue"],
            "gapFormula": "abs(reference - agent) / max(reference, agent)",
            "targetGap": 0.1,
            "targetScoreRule": (
                "The task 2 target is 5.0 when the gap is at or below 0.10. The target decreases "
                "linearly to 0.0 as the gap grows from 0.10 to 1.0."
            ),
        },
        "notes": (
            "The target comes from the reference metric and the five derived key points. "
            "ReproduceBench does not publish a per-paper agent grade."
        ),
    }
    return document


def base_document(paper_id: str, paper: dict[str, Any]) -> dict[str, Any]:
    """Return the shared top-level fields of one evaluation document."""
    return {
        "schemaVersion": 1,
        "paperId": paper_id,
        "paper": {
            "title": paper["title"],
            "year": paper["year"],
            "firstAuthor": paper["firstAuthor"],
            "authors": paper["authors"],
            "fileName": f"papers/{paper_id}.pdf",
        },
        "source": {
            "benchmark": paper["benchmark"],
            "benchmarkId": paper["benchmarkId"],
            "retrievedAt": RETRIEVED_AT,
        },
        "rubric": {},
        "evaluation": {},
    }


def validate_document(document: dict[str, Any], paper_id: str) -> list[str]:
    """Return one problem string for each check that one evaluation document fails."""
    problems: list[str] = []
    for field in ("schemaVersion", "paperId", "paper", "source", "rubric", "evaluation"):
        if field not in document:
            problems.append(f"{paper_id}: missing field {field}.")
    if document.get("paperId") != paper_id:
        problems.append(f"{paper_id}: paperId does not match the file name.")
    tasks = document.get("rubric", {}).get("tasks", [])
    if [item.get("task") for item in tasks] != [1, 2, 3, 4, 5]:
        problems.append(f"{paper_id}: the native rubric must hold tasks 1 to 5 in order.")
    anchors = document.get("rubric", {}).get("aspects", {}).get("anchors", {})
    for aspect in ASPECT_IDS:
        keys = sorted(anchors.get(aspect, {}).keys())
        if keys != [str(number) for number in range(6)]:
            problems.append(f"{paper_id}: aspect {aspect} does not hold six anchors.")
    weights = document.get("rubric", {}).get("aspects", {}).get("weights", {})
    aspect_sum = sum(weights.get(aspect, 0) for aspect in ASPECT_IDS)
    if abs(aspect_sum - 1.0) > 1e-9:
        problems.append(f"{paper_id}: the aspect weights do not sum to one.")
    if not 0 <= weights.get("weakest", -1) <= 0.5:
        problems.append(f"{paper_id}: the weakest weight is outside zero to 0.5.")
    for item in document.get("evaluation", {}).get("tasks", []):
        score = item.get("target_score")
        if not isinstance(score, (int, float)) or not 0 <= score <= 5:
            problems.append(f"{paper_id}: task {item.get('task')} target score is invalid.")
    paper_path = PAPER_DIRECTORY / f"{paper_id}.pdf"
    if not paper_path.exists():
        problems.append(f"{paper_id}: the paper file is absent.")
    return problems


def build_all() -> list[str]:
    """Build every evaluation file and return the list of validation problems."""
    EVALUATION_DIRECTORY.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    for paper_id in sorted(PAPERS):
        paper = PAPERS[paper_id]
        if paper["benchmark"] == "PaperBench":
            document = build_paperbench(paper_id, paper)
        elif paper["benchmark"] == "ReproduceBench":
            document = build_reproducebench(paper_id, paper)
        else:
            problems.append(f"{paper_id}: unknown benchmark {paper['benchmark']}.")
            continue
        problems.extend(validate_document(document, paper_id))
        write_json(EVALUATION_DIRECTORY / f"{paper_id}.json", document)
    return problems


def check_all() -> list[str]:
    """Validate the written evaluation files without a rewrite."""
    problems: list[str] = []
    for paper_id in sorted(PAPERS):
        file_path = EVALUATION_DIRECTORY / f"{paper_id}.json"
        if not file_path.exists():
            problems.append(f"{paper_id}: the evaluation file is absent.")
            continue
        problems.extend(validate_document(read_json(file_path), paper_id))
    return problems


def main() -> int:
    """Build or check every evaluation file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate without a rewrite")
    arguments = parser.parse_args()
    problems = check_all() if arguments.check else build_all()
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        return 1
    action = "Checked" if arguments.check else "Built"
    print(f"{action} {len(PAPERS)} evaluation files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
