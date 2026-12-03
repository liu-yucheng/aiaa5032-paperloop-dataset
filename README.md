# aiaa5032-paperloop-dataset

The PaperLoop dataset for the AIAA5032 course project at HKUST(GZ) in the Fall 2026-2027 semester.

## About

This dataset contains 28 papers.
17 papers come from PaperBench.
11 papers come from ReproduceBench.
Each paper contains a web link to a public code repository that is written primarily in Python.
See [paper-filter.md](./paper-filter.md) for the paper filter.

## Structure

The `dataset/papers/` directory contains one Portable Document Format file for each paper.
The `dataset/rubrics/` directory contains one evaluation file for each paper.
The two files of one paper share one base name.
The base name has the form `YEAR_AUTHORS_SHORT-TITLE`.
The authors field contains the first author and "Etal" when the paper has more than two authors.
For example, `2021_Desai-Etal_TimeVAE.pdf` is the TimeVAE paper by Desai and other authors from 2021.
The file `dataset/rubrics/2021_Desai-Etal_TimeVAE.json` holds the rubric and the reference evaluation
of that paper.

Each evaluation file holds the PaperLoop-native rubric and the original benchmark material.
The native rubric uses the five tasks and the five quality aspects of the agentic system.
The original PaperBench rubric is copied without a change.
The five ReproduceBench key points are derived from the paper and marked as derived.
The reference evaluation records the target for each task and the benchmark evidence.
Read [evals_design.md](./evals_design.md) for the schema, the derivation rules, and the scoring rules.

## Build

The evaluation files are generated from the paper list and the benchmark sources.
Run the build from the repository root:

```bash
python tools/build_evals.py
python tools/build_evals.py --check
```

The build caches the original PaperBench rubrics under `.cache/paperbench/`.
The cache is not part of the commit.
The output uses UTF-8, LF line endings, and a final newline.

## The PaperLoop Team

The PaperLoop Team develops and maintains this dataset:

- CHEN Fangda
- HUANG Junkai
- LIU Chang
- LIU Yucheng
- RONG Yan

All members contribute equally.
Audit your contribution and treat your teammates equally.

## Copyright

```text
Copyright (C) 2026 The PaperLoop Team. Released under the GNU AGPL 3.0 and CC BY-NC-SA 4.0 Licenses.

Textual contents are released under the GNU AGPL 3.0 License.
See [LICENSE](./LICENSE) and https://www.gnu.org/licenses/agpl-3.0.txt.

Non-textual contents are released under the CC BY-NC-SA 4.0 License.
See [license-2](./license-2) and https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.txt.
```
