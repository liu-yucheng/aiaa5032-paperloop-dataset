# Evaluation Design

This document states how the dataset evaluates a paper and how the dataset builds each evaluation.
The companion agentic system is `aiaa5032-paperloop`.
The system treats one paper as one data item and one evaluation as the loss function.

## Purpose

The dataset supports three uses of the agentic system: training, validation, and test.
The training split tunes the agentic system.
The validation split selects or rolls back a parameters version.
The test split reports the final quality.
Each use needs three inputs for one paper: the paper file, a rubric, and a reference evaluation.
The rubric states what a correct reproduction must contain.
The reference evaluation states the target score and the benchmark evidence that support that target.

## Directory layout

The dataset uses two directories.

```text
dataset/
  papers/
    <Year>_<First-Author>[-Etal]_<Short-Title>.pdf
  rubrics/
    <Year>_<First-Author>[-Etal]_<Short-Title>.json
```

One file in `papers/` holds one paper.
One file in `rubrics/` holds the rubric and the reference evaluation of the paper with the same base name.
The base name has three fields: the publication year, the first author, and the short title.
The author field carries the suffix `-Etal` when the paper has three or more authors.
The short title carries the main words of the paper title, joined by hyphens.

## Benchmark sources

The dataset draws each paper from one of two public benchmarks.
The field `source.benchmark` records the benchmark name.
The field `source.benchmarkId` records the identifier of the paper inside that benchmark.

### PaperBench

PaperBench publishes one `rubric.json` file for each paper.
The rubric is a weighted tree.
A tree node has `id`, `requirements`, `weight`, `sub_tasks`, `task_category`, and
`finegrained_task_category`.
A leaf node holds the concrete requirement that a grader checks.
The three task categories are `Code Development`, `Code Execution`, and `Result Analysis`.
The source is `https://github.com/openai/frontier-evals/tree/main/project/paperbench/data/papers`.
The dataset copies the original rubric into the field `rubric.benchmark` and keeps its tree unchanged.

### ReproduceBench

ReproduceBench publishes one reference implementation and one target metric value for each paper.
The reference implementation lives in the ReproduceBench dataset archive.
The target metric values live in `evaluation/cal_per_gap.py` of `AI9Stars/AutoReproduce`.
ReproduceBench does not publish static evaluation points.
The benchmark generates five key points from the paper text at evaluation time.
The dataset therefore derives five key points from the paper file for each ReproduceBench paper.
The field `rubric.benchmark.keyPoints` records the five derived points.
Each derived point names the paper section that supports it.
The reference evaluation records the target metric value and the performance-gap formula.

## Evaluation file schema

One evaluation file has four top-level blocks.

```json
{
  "schemaVersion": 1,
  "paperId": "<Year>_<First-Author>[-Etal]_<Short-Title>",
  "paper": {},
  "source": {},
  "rubric": {},
  "evaluation": {}
}
```

The field `schemaVersion` is the version of this dataset schema.
The field `paperId` equals the file base name.
The block `paper` holds the title, the year, the author list, the first author, and the paper file path.
The block `source` holds the benchmark name, the benchmark identifier, the source addresses, the
license note, and the retrieval date.
The block `rubric` holds the native rubric and the original benchmark rubric.
The block `evaluation` holds the reference evaluation and the benchmark-level targets.

## Native rubric

The native rubric maps the benchmark material onto the five tasks of the agentic system.
The five tasks are fixed.
The task map is the same for every paper.

| Task | Stage | Product |
| --- | --- | --- |
| 1 | `runtime_setup` | The original code runs at the minimal scale. |
| 2 | `reproduction_code` | The reproduction library, its documentation, and its runs. |
| 3 | `reproduction_report` | The reproduction report, the exploration record, and the report assets. |
| 4 | `innovation_code` | The innovation library, its hypothesis, and its runs. |
| 5 | `innovation_report` | The innovation report and its report assets. |

Each task record has `task`, `stage`, `title`, `product`, `criteria`, and `evidence`.
The field `criteria` lists the concrete checks that the task must satisfy.
One criterion has `id`, `text`, `origin`, and optional `benchmarkCategory`.
The origin is `benchmark` when the check comes from a benchmark requirement.
The origin is `derived` when the check comes from the paper method or the task contract.
The field `evidence` lists the paths that a grader can inspect for that task.

The native rubric uses five quality aspects.
The aspects are `completion`, `correctness`, `depth`, `presentation`, and `reproducibility`.
Each aspect has one definition and six anchors.
An anchor is the meaning of one score from zero to five.
The definition of each aspect is the definition of the agentic system.

| Aspect | What the aspect scores |
| --- | --- |
| `completion` | Every named artifact and behavior exists and works end to end. |
| `correctness` | The recorded evidence supports each claim and each number. |
| `depth` | The deliverable names the gap, the limit, and the reason, not only the outcome. |
| `presentation` | The report, the documentation website, and the assets are complete and readable. |
| `reproducibility` | The commands, the seed, the versions, and the inputs repeat every recorded run. |

The aspect weights are the weights of the agentic system.
The five aspect weights are 0.2 each.
The weight `weakest` is 0.4.
The score of one task is `(1 - weakest) * sum(weight * aspect) + weakest * min(aspect)`.
The task loss is `1 - score / 5`.
The loss of one paper is the mean task loss over the five tasks.
An unscored task counts as a loss of 1.0.
The weights stay read-only during training, so two parameters versions produce comparable losses.

## How a PaperBench rubric becomes a native rubric

The build converts the PaperBench tree in four steps.

1. Read every leaf of the tree.
2. Group each leaf by its `task_category` and its `finegrained_task_category`.
3. Map each leaf to a native task.
4. Copy the leaf requirement text into the native criteria of that task.

The mapping follows the product boundary of each task.
A leaf with the category `Code Development` and a method or model requirement maps to task 2.
A leaf with the category `Code Development` and the fine-grained category `Environment & Infrastructure
Setup` maps to task 1.
A leaf with the category `Code Development` and an installation, a dependency, a CUDA, a GPU, or a Docker
requirement maps to task 1.
A leaf with the category `Code Development` and another requirement maps to task 2.
A leaf with the category `Code Execution` maps to task 2, because the run must prove the code.
A leaf with the category `Result Analysis` maps to task 3, because the report must state the result.
A leaf with the fine-grained category `Logging, Analysis & Presentation` maps to task 3.
The innovation tasks 4 and 5 have no PaperBench leaf, because PaperBench does not score innovation.
The build derives the criteria of tasks 4 and 5 from the paper method, the paper limitations, and the
innovation contract of the agentic system.

The native rubric keeps the leaf weight as a relative importance value inside its task.
The build normalizes the leaf weight inside one task to a share from zero to one.
The native rubric does not change the original tree.
The original tree stays in `rubric.benchmark` for provenance.

## How a ReproduceBench paper becomes a native rubric

The build writes five key points for one ReproduceBench paper.
The five points follow the benchmark recipe: three points on the method, one point on the
hyperparameters, and one point on the training setup.
Each key point has a statement, a paper section, and a mapping to a native task.
The three method points map to task 2.
The hyperparameter point maps to task 2.
The training setup point maps to task 2 when it concerns the training loop, and to task 1 when it
concerns the environment.
The build derives the criteria of task 3 from the reference metric and the required comparison.
The build derives the criteria of tasks 4 and 5 from the paper method and the innovation contract.

The build marks each derived item with the origin `derived` and the method `reproducebench-key-points`.
The build never presents a derived item as a published benchmark requirement.

## How the reference evaluation is made

The reference evaluation is a target, not a recorded agent grade.
Neither benchmark publishes a per-paper agent grade for our purpose.
The dataset therefore computes the target from the benchmark material.

### PaperBench target

The build computes four values for each category of one PaperBench rubric.
The values are the leaf count, the weight sum, the weight share, and the fine-grained category
histogram.
The build stores the same values for each native task.
The target score of one task is 5.0, because a full reproduction must satisfy every leaf of that task.
The target loss of one task is `1 - targetScore / 5`, which is 0.0.
The build records the leaf count and the weight share as the evidence of the target.
A task with no leaf uses the task contract and gets the target score 5.0.
The build marks the basis of that task as `task-contract`.
The innovation tasks receive the same target as the reproduction code task, because the benchmark
does not score them.

### ReproduceBench target

The build records the target metric name, the target metric value, and the metric direction.
The build records the performance-gap formula from `evaluation/cal_per_gap.py`.
The formula is `abs(reference - agent) / max(reference, agent)`.
A smaller gap is better.
The target score of task 2 is 5.0 when the gap is at or below 0.10.
The target score decreases linearly to 0.0 as the gap grows from 0.10 to 1.0.
The build records the five key points as the evidence of the target.
The target of tasks 1, 3, 4, and 5 comes from the task contract, because ReproduceBench scores only
the reproduction.

### Common target rules

The target score stays between 0 and 5.
The target loss stays between 0 and 1.
The build records `evaluation.kind` as `reference`.
The build records `evaluation.notes` with one sentence that names the source and the limit.
The build never writes a target that the source does not support.

## Validation

The build checks each evaluation file before it writes the file.
The check requires the six top-level fields.
The check requires five task records with the fixed task numbers and stages.
The check requires each aspect anchor set to hold the six scores from zero to five.
The check requires the aspect weights to sum to one and the weight `weakest` to stay from zero to 0.5.
The check requires the paper file to exist in `dataset/papers/`.
The check requires the reference target to stay from zero to five.
The check requires the file to end with a newline and to use UTF-8 and LF.

## Reproducibility

The build records the retrieval date and the source commit in `source`.
The build copies the original PaperBench rubric without a change.
The build records the five derived ReproduceBench key points with their supporting section.
A reader can repeat the build with the same source commit and the same paper files.
The build does not call a model to write a target or a rubric.
A derived key point is a fixed text in the evaluation file, so the file is stable.

## Limitations

PaperBench does not score the innovation tasks.
The native rubric derives the innovation criteria, so the innovation target is softer than the
reproduction target.
ReproduceBench does not publish static evaluation points.
The derived key points are a faithful summary, but they are not the original benchmark output.
Neither benchmark publishes a per-paper agent grade.
The reference evaluation is a target that comes from the rubric, not a recorded run.

## Versioning

A change to the schema increments `schemaVersion`.
A change to a rubric or a target for a paper changes the evaluation file of that paper.
The dataset version follows the semantic version of the repository.
A minor version adds or changes the evaluation content.
A patch version fixes a typographical error.
