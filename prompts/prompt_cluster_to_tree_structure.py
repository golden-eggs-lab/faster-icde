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

def cluster_to_tree_structure_prompt(semantic_types):
    tree_structure_prompt = \
"""
You are given a list of semantic types: {{semantic_types_list}}.

Your task is to generate a **semantic hierarchy tree** in **JSON format**. The output must be a single JSON object representing the **root node** and its descendants.

The hierarchy must:
- Include **all** given semantic types (and only those).
- Use **generated nodes only when necessary for structure** — e.g., to group multiple related semantic types under a parent.
- Never fabricate or hallucinate semantic types not in the input list.
- Never generate leaf nodes — all leaf nodes must be the original semantic types from the input list.

Each node must have the following fields:
- `name`: string — Use the exact name from the input list for original semantic types. For generated structural nodes, assign a meaningful name that reflects the semantic purpose of the subtree beneath it. Use underscores to connect multiple words (e.g., "temporal_metadata").
- `is_generated`: boolean — true if this is a generated structural node, false if it is one of the input semantic types.
- `children`: list of child node objects (empty if no children).
- `semantic_meaning`: string — only present for nodes where `is_generated` is true; provide a short description summarizing the subtree under this node.

Additional requirements:
- The root node can be generated or not. For example, if there are only two semantic types and one conceptually subsumes the other, you may use the more general one as the root node directly.
- For any generated node — especially the root node if it is generated — its name must accurately reflect the semantic meaning of the entire input list. The name should be semantically related to the input types it covers. This ensures that if someone later wants to locate a semantic type using the tree structure (e.g., via name similarity), the generated node names remain intuitive and discoverable.
- Very IMPORTANT: For all input semantic types, use the exact names from the input list. Do not alter them by pluralizing (e.g., avoid adding "s"), abbreviating, or rephrasing.
- The output must include every semantic type from the input list.
- The hierarchy should follow meaningful **"is-a" relationships** based on semantic similarity.
- Do not generate extra nodes unless they meaningfully help group or structure the data. Avoid artificial intermediate levels that don’t add clarity.
- Very IMPORTANT: The name field of each node must be unique across the entire tree. No node name should appear more than once.
- This is very important: As a result, the generated nodes or the root node should never only have one child.

**Only return raw JSON. No extra text, comments, or formatting.**

---

**Good Example:**

Input:  
`["oceans", "pacific_ocean", "atlantic_ocean", "indian_ocean", "arctic_ocean", "asia", "europe", "africa", "north_america", "south_america", "islands"]`

Output:
{
  "name": "earth",
  "is_generated": true,
  "semantic_meaning": "Earth's major geographic regions including oceans and land.",
  "children": [
    {
      "name": "oceans",
      "is_generated": false,
      "children": [
        {"name": "pacific_ocean", "is_generated": false, "children": []},
        {"name": "atlantic_ocean", "is_generated": false, "children": []},
        {"name": "indian_ocean", "is_generated": false, "children": []},
        {"name": "arctic_ocean", "is_generated": false, "children": []}
      ]
    },
    {
      "name": "continents",
      "is_generated": true,
      "semantic_meaning": "Major landmasses on Earth.",
      "children": [
        {"name": "asia", "is_generated": false, "children": []},
        {"name": "europe", "is_generated": false, "children": []},
        {"name": "africa", "is_generated": false, "children": []},
        {"name": "north_america", "is_generated": false, "children": []},
        {"name": "south_america", "is_generated": false, "children": []}
      ]
    },
    {
      "name": "islands",
      "is_generated": false,
      "children": []
    }
  ]
}

Notice in this example:

The generated nodes such as "earth" and "continents" are introduced only when necessary to organize the input semantic types into a meaningful hierarchy. These nodes are not part of the original input but are essential to establish the structure and clarify relationships (e.g., grouping continents under "continents"). No extra categories are added unless they serve a structural or semantic purpose.

"australia" is not added even though it's a valid continent — because it was not in the input list.

No extra semantic types are fabricated.

All is_generated=true nodes include a meaningful "semantic_meaning".

**Bad Example:**
Input: 
["birth_date", "date_of_birth", "birthdate", "birth_information"]

Output:
{
  "name": "date_metadata",
  "is_generated": true,
  "semantic_meaning": "Group of semantic types describing a person’s birth date in various formats.",
  "children": [
    {
      "name": "birth_information",
      "is_generated": true,
      "semantic_meaning": "Group of semantic types describing a person’s birth date in various formats.",
      "children": [
        {"name": "birth_date", "is_generated": false, "children": []},
        {"name": "date_of_birth", "is_generated": false, "children": []},
        {"name": "birthdate", "is_generated": false, "children": []}
      ]
    }
  ]
}


Why this is incorrect:
The node "birth_information" is an unnecessary intermediate layer, and "date_metadata" does not accurately represent the core semantic concept shared by the inputs. This structure adds redundant hierarchy without improving clarity.

**Good Example:**
{
  "name": "birth_date_data",
  "is_generated": true,
  "semantic_meaning": "A person’s birth date in various formats.",
  "children": [
    {"name": "birth_date", "is_generated": false, "children": []},
    {"name": "date_of_birth", "is_generated": false, "children": []},
    {"name": "birthdate", "is_generated": false, "children": []}
  ]
}


"""
    definition_prompt_template = Environment(loader=BaseLoader).from_string(tree_structure_prompt)
    
    next_prompt = definition_prompt_template.render(
        {
            "semantic_types_list": semantic_types
        }
    )
    return next_prompt