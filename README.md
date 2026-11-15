# aiaa5032-paperloop-dataset

The PaperLoop dataset for the AIAA5032 course project at HKUST(GZ) in the Fall 2026-2027 semester.

## About

This dataset contains 28 papers from PaperBench or ReproduceBench.
Each paper contains a web link to a public code repository that is written primarily in Python.
See [paper-filter.md](./paper-filter.md) for the paper filter.

## Structure

The `dataset/` directory contains one Portable Document Format file for each paper.
The file name has the form `YEAR_AUTHORS_SHORT-TITLE.pdf`.
The authors field contains the first author and "Etal" when the paper has more than two authors.
For example, `2021_Desai-Etal_TimeVAE.pdf` is the TimeVAE paper by Desai and other authors from 2021.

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
