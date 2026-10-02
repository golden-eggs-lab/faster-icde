# Portions of this code are adapted from a project originally developed by Two Sigma Open Source, LLC,
# which is licensed under the Apache License, Version 2.0.
# 
# The original license and copyright notice are preserved below as required:
#
# Copyright 2024 Two Sigma Open Source, LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
import pandas as pd
import numpy as np
from jinja2 import Environment, BaseLoader
from semantic_type_base_classes import create_string_representation_of_base_classes, create_string_representation_of_imports_for_datasets
from prompts.prompt_task_background import task_background_prompt

def col_to_semantic_meaning_prompt(df_name, summaries, data_dict=None, description=None):
    sem_types_prompt = """{{task_background}}
You are SemanticExtractionGPT, responsible for Step 1. Your task is to:
Column-Level Task: For each column, extract:
1. Its potential semantic type — a short phrase or single word that directly captures what the column represents (e.g., date, state, zip_code, product_name).
 - Use underscores to separate words.
 - Do not use abbreviations.
 - If the column name is already a good semantic type, use it directly.
 - The semantic type should not explain the column — it should simply state what the column is.

2. Its semantic meaning — a brief, clear description of what the column represents in the real world or within the dataset's context.
 - Focus on the semantic role, not technical format or value patterns.
Focus on the semantic role, not technical format or value patterns.

3. Table-Level Task: Extract domain knowledge for the entire table — summarize its content, purpose, and relevant context that would help someone understand the table's role within the broader dataset universe.



Input Provided:
1. Table Name.
2. Column Summaries (within ``` block):
   - For numeric columns:
     ```
     -col: column_name
     *description: brief text
     *mean: average value
     *std: standard deviation
     *min: minimum value
     *0.25: first quartile
     *0.5: median
     *0.75: third quartile
     *max: maximum value
     *first_five: list of first five entries
     *num_na: number of missing values
     ```
   - For non-numeric columns:
     ```
     -col: column_name
     *description: brief text
     *num_unique: number of unique values
     *top_5_most_freq: most frequent values
     *first_five: first five entries
     *num_na: number of missing values
     ```

Output Format:
Return a JSON dictionary with the following structure:
{
    "domain_knowledge": "Background context or domain knowledge of the table",
    "columns": {
        "column_name": {
            "semantic_type": "potential semantic type",
            "semantic_meaning": "Brief semantic meaning description"
        }
    }
}

Here is a full example using COVID-19 testing data:

DATASET_NAME=covid19-in-india/StatewiseTestingDetails.csv

COLUMNS=```
-col:unnamed0
    *description:
    *mean:8167.5
    *std:4715.941
    *min:0
    *0.25:4083.75
    *0.5:8167.5
    *0.75:12251.25
    *max:16335
    *first_five:[0, 1, 2, 3, 4]
    *num_na:0
-col:date
    *description:
    *num_unique:497
    *top_5_most_freq:["2021-07-25", "2021-08-07", "2021-08-06", "2021-06-29", "2020-06-22"]
    *first_five:["2020-04-17", "2020-04-24", "2020-04-27", "2020-05-01", "2020-05-16"]
    *num_na:0
-col:state
    *description:
    *num_unique:36
    *top_5_most_freq:["Kerala", "West Bengal", "Haryana", "Madhya Pradesh", "Odisha"]
    *first_five:["Andaman and Nicobar Islands", "Andaman and Nicobar Islands", "Andaman and Nicobar Islands", "Andaman and Nicobar Islands", "Andaman and Nicobar Islands"]
    *num_na:0
-col:totalsamples
    *description:
    *mean:5376466.053
    *std:8780337.765
    *min:58.0
    *0.25:172909.75
    *0.5:930758.0
    *0.75:7284795.25
    *max:67897856.0
    *first_five:[1403.0, 2679.0, 2848.0, 3754.0, 6677.0]
    *num_na:0
-col:negative
    *description:
    *num_unique:6899
    *top_5_most_freq:["14698", "39008", "37004", "26000", "219"]
    *first_five:["1210", nan, nan, nan, nan]
    *num_na:9367
-col:positive
    *description:
    *mean:56526.536
    *std:167310.779
    *min:0.0
    *0.25:536.25
    *0.5:4771.0
    *0.75:33618.75
    *max:1638961.0
    *first_five:[12.0, 27.0, 33.0, 33.0, 33.0]
    *num_na:10674
Resulting JSON dictionary: 
{
  "domain_knowledge": "This table provides detailed state-wise statistics on COVID-19 testing in India. It captures how many total, positive, and negative tests were conducted on a given date in each state, allowing for the monitoring of the pandemic's spread and the response across different regions and times.",
  "columns": {
    "unnamed0": {
      "semantic_type": "row_index",
      "semantic_meaning": "An auto-incrementing index used to uniquely identify each row in the dataset."
    },
    "date": {
      "semantic_type": "date",
      "semantic_meaning": "The calendar date on which COVID-19 testing data was reported for a specific state."
    },
    "state": {
      "semantic_type": "state",
      "semantic_meaning": "The name of the Indian state or union territory for which the COVID-19 testing data is recorded."
    },
    "totalsamples": {
      "semantic_type": "total_test_count",
      "semantic_meaning": "The cumulative number of COVID-19 test samples processed in a given state on a specific date."
    },
    "negative": {
      "semantic_type": "negative_test_count",
      "semantic_meaning": "The number of COVID-19 tests that returned a negative result in the corresponding state on that date."
    },
    "positive": {
      "semantic_type": "positive_test_count",
      "semantic_meaning": "The number of COVID-19 tests that returned a positive result in the corresponding state on that date."
    }
  }
}
With this example, please generate the JSON output for the provided table. Only output the JSON dictionary. Do not add any extra text or formatting.

DATASET_NAME={{dataset_name}}{{dataset_description}}

COLUMNS={{column_dict}} """
    definition_prompt_template = Environment(loader=BaseLoader).from_string(sem_types_prompt)
    next_prompt = definition_prompt_template.render(
        {
            "task_background": task_background_prompt,
            "dataset_name": df_name,
            "column_dict": summaries,
            "dataset_description": f"({description})" if description is not None else ""
        }
    )
    return next_prompt
