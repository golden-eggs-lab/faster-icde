# Faster: Open-World Functionally Augmented Semantic Type Discovery with Foundation Models

---

## Abstract

Semantic types are a key abstraction for understanding relational tables and supporting downstream tasks. However, existing column type annotation (CTA) systems mainly output semantic labels from a predefined vocabulary, which often fails to make data operational: even correctly typed columns may contain heterogeneous units, scales, and formats, requiring users to manually write type-specific normalization, validation, and transformation code. These last-mile steps limit automation over large and open data collections.

We present Faster, a context-driven system for open-world functionally augmented semantic typing. Faster discovers the semantic types of a data collection, equips each type with executable logic that canonicalizes and validates its values, and organizes the types into a grounded semantic forest. Built on foundation models, Faster aggregates semantic evidence across columns, tables, and data products to synthesize functional semantic types (FSTs) and consolidates redundant ones. Experiments on nine real-world data universes show that, compared with the closest prior system, Faster produces fewer redundant types, more faithful and better-scoped type names, and more robust executable logic, and that it remains competitive with dedicated methods on closed-world CTA and the downstream task of top-k semantic join discovery.

---

## System Overview

![System Overview](./figures/Faster_overview.png)

---

## Setup

### 1. Install Environment

We use `conda` for dependency management. Run:

```bash
conda env create -f environment.yml
conda activate your-env-name
```

### 2. Set Your OpenAI API Key

```bash
export OPENAI_API_KEY=your-api-key
```

---

## Data Preparation

Organize your data under the assets/ directory like so:

```
assets/{data_universe_name}/tables/{product_name}/{table_name}.csv
```

Example:

```
assets/biodivtab/tables/product1/table1.csv
```

We provide a sample data universe [`BiodivTab`](https://zenodo.org/records/5584180).

> **Note:** For demonstration purposes, we made adaptations to this dataset, including renaming products and selecting a subset of tables.

### Data universes used in the paper

| Domain | Data universe | Source |
|---|---|---|
| General | Kaggle | https://github.com/twosigma/functional_semantic_types/blob/main/assets/kaggle/kaggle_dataset_data_df.csv |
| General | Harvard | https://github.com/twosigma/functional_semantic_types/blob/main/assets/harvard/harvard_dataset_data_df.csv |
| General | WikiData | https://zenodo.org/records/14207232 |
| General | GitTables | https://github.com/sem-tab-challenge/2022/blob/main/datasets/GitTables_SemTab_2022_tables.zip |
| Biomedical | BiodivTab | https://zenodo.org/records/5584180 |
| Biomedical | tBioDivL | https://zenodo.org/records/10283083 |
| Biomedical | tBioMedL | https://zenodo.org/records/10283119 |
| Finance | Finance (SEC Financial Statement Data Sets) | https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets |
| Legal | Patent (PatentsView data download tables) | https://patentsview.org/download/data-download-tables |

---

## Building Graphs

To build the graph using either the faster or fstogen pipeline:

```bash
# Faster
bash build_graph.sh biodivtab faster 1

# FSTO-Gen
bash build_graph.sh biodivtab fstogen 1
```

Graphs will be saved under:

```
assets/biodivtab/graph/
```

---

## Building Semantic Forests

Once the Faster graph is built, construct the semantic forest:

```bash
bash build_forest.sh biodivtab 1
```

Forests are stored at:

```
assets/biodivtab/forest/
```

---

## Project Structure

```
Faster/
├── assets/                      
│   └── biodivtab/              
│       ├── forest/             # Output semantic forests
│       ├── graph/              # Output graphs
│       ├── tables/             # Input tables (organized by product)
│       ├── forest_stats.csv    # Stats log for forest generation
│       └── graph_stats.csv     # Stats log for graph generation
│
├── prompts/                    # Prompt templates for LLM interactions
│
├── build_graph.py              # Main script to launch graph building
├── build_graph.sh              # Shell wrapper for graph building
├── build_forest.py             # Main script to launch forest building
├── build_forest.sh             # Shell wrapper for forest building
│
├── pipeline_graph.py           # Graph generation pipeline logic
├── pipeline_forest.py          # Forest generation pipeline logic
├── creater.py                  # Graph creator classes to initialize pipeline
├── forest_utils.py             # Utilities for semantic forest
├── code_parsing.py             # Parsing and standardizing FSTs
├── prompt_utils.py             # Helpers for prompt crafting and token counting
├── ray_cmds.py                 # Ray-based parallel LLM calling functions
├── util.py                     # Data loading and preprocessing utils
├── semantic_type_base_classes.py
└── semantic_type_base_classes_gen.py
```

---

## Logging and Results

Graph build stats:

```
assets/graph_stats.csv
```

Forest build stats:

```
assets/forest_stats.csv
```

Each record logs token usage, API calls, runtime, and run mode.

---


## Complete Tables

For space, the paper reports a subset of the rows of the following tables; this section gives each table in full.

### Construction outputs of FSTO-Gen and Faster

Number of annotated columns, P-FSTs, G-FSTs, and semantic trees on each data universe. The paper reports the rows of Faster.

| Domain | Universe | Method | # Annotated columns | # P-FSTs | # G-FSTs | # Semantic trees |
|---|---|---|---|---|---|---|
| General | Kaggle | FSTO-Gen | 7,861 | 3,775 | 2,622 | -- |
| General | Kaggle | Faster | 8,198 | 4,254 | 3,241 | 1,378 |
| General | Harvard | FSTO-Gen | 6,451 | 2,747 | 2,477 | -- |
| General | Harvard | Faster | 5,372 | 3,497 | 3,375 | 1,501 |
| General | WikiData | FSTO-Gen | 1,675 | 1,425 | 552 | -- |
| General | WikiData | Faster | 1,574 | 1,521 | 803 | 264 |
| General | GitTables | FSTO-Gen | 4,312 | 2,326 | 1,020 | -- |
| General | GitTables | Faster | 4,351 | 3,810 | 2,378 | 1,152 |
| Biomedical | BiodivTab | FSTO-Gen | 784 | 663 | 274 | -- |
| Biomedical | BiodivTab | Faster | 805 | 802 | 300 | 68 |
| Biomedical | tBioDivL | FSTO-Gen | 3,309 | 2,530 | 845 | -- |
| Biomedical | tBioDivL | Faster | 3,426 | 3,374 | 1,486 | 526 |
| Biomedical | tBioMedL | FSTO-Gen | 3,093 | 2,204 | 830 | -- |
| Biomedical | tBioMedL | Faster | 3,171 | 3,090 | 1,397 | 526 |
| Finance | Finance | FSTO-Gen | 511 | 371 | 150 | -- |
| Finance | Finance | Faster | 506 | 384 | 223 | 62 |
| Legal | Patent | FSTO-Gen | 51 | 49 | 42 | -- |
| Legal | Patent | Faster | 45 | 45 | 39 | 21 |

### Construction cost

LLM usage and runtime of building FSTs and semantic forests. The paper reports the total cost and the runtimes.

| Measure | Kaggle FSTO-Gen | Kaggle Faster | Harvard FSTO-Gen | Harvard Faster | WikiData FSTO-Gen | WikiData Faster | GitTables FSTO-Gen | GitTables Faster | BiodivTab FSTO-Gen | BiodivTab Faster | tBioDivL FSTO-Gen | tBioDivL Faster | tBioMedL FSTO-Gen | tBioMedL Faster | Finance FSTO-Gen | Finance Faster | Patent FSTO-Gen | Patent Faster |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Input tokens (M) | 6.75 | 9.24 | 3.38 | 9.83 | 1.14 | 3.92 | 3.26 | 7.41 | 0.69 | 1.13 | 4.05 | 6.03 | 3.86 | 5.68 | 0.41 | 0.60 | 0.09 | 0.13 |
| Output tokens (M) | 2.04 | 2.39 | 0.82 | 2.08 | 0.28 | 0.73 | 0.79 | 1.96 | 0.23 | 0.35 | 1.24 | 1.64 | 1.08 | 1.44 | 0.14 | 0.17 | 0.03 | 0.03 |
| Total cost (USD) | 2.24 | 2.82 | 1.00 | 2.72 | 0.34 | 1.03 | 0.96 | 2.28 | 0.24 | 0.38 | 1.35 | 1.89 | 1.23 | 1.72 | 0.15 | 0.19 | 0.03 | 0.04 |
| FST runtime (min) | 32.7 | 38.6 | 23.3 | 38.0 | 5.6 | 12.4 | 24.9 | 29.1 | 3.4 | 4.4 | 22.1 | 19.3 | 24.9 | 29.5 | 1.9 | 2.6 | 0.8 | 0.8 |
| Semantic forest runtime (min) | -- | 6.3 | -- | 1.0 | -- | 0.4 | -- | 1.2 | -- | 0.3 | -- | 0.6 | -- | 5.7 | -- | 0.3 | -- | 0.2 |

## Experimental Details

### OpenData_het: value-preserving rewrite rules

OpenData_het is built from OpenData by a value-preserving rewrite: each value keeps its meaning but its surface form may change. Every column is rewritten by a single transformation selected from its inferred type:

- **Years**: `2006` becomes `FY2006`, `2,006`, or `Year 2006`.
- **Numbers**: thousands separators and trailing units.
- **Dates**: reformatting across common patterns.
- **Categorical values**: generic word abbreviation (e.g., `Department` -> `Dept`), token reordering (e.g., `"Smith, John"` -> `"John Smith"`), and low-cardinality encoding (e.g., `Male` -> `M`).

### Encoders for FST naming fidelity

The embedding-based similarities between FST names and ground-truth labels use four pre-trained encoders:

| Encoder | Source | Model ID |
|---|---|---|
| fastText | Facebook AI | `cc.en.300.bin` |
| MiniLM | Sentence-Transformers | `all-MiniLM-L6-v2` |
| ada-002 | OpenAI | `text-embedding-ada-002` |
| word2vec | Google | `word2vec-google-news-300` |

### Annotation decision flow for scope fitness

Annotators assign each sampled FST name one of five mutually exclusive categories (`Just Right`, `Too Broad`, `Too Specific`, `Slightly Wrong`, `Totally Wrong`) by following this decision flow:

```
Is it just right?
-> Yes -> Label: Just Right
-> No  ->
    Is it totally wrong?
    -> Yes -> Label: Totally Wrong
    -> No  ->
        Is it slightly wrong?
        -> Yes ->
            Is it too broad or too specific?
            -> Yes -> Label: Too Broad or Too Specific
            -> No  -> Label: Slightly Wrong
```

---

## Citation

Coming soon — citation info will be added upon paper publication.

---

## Acknowledgments

Some components in this repository are adapted from open-source contributions by Two Sigma Open Source, LLC under the Apache 2.0 License. See license headers in relevant files for details.
