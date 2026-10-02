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
from jinja2 import Environment, BaseLoader
from semantic_type_base_classes import create_string_representation_of_base_classes, create_string_representation_of_imports_for_datasets
from prompts.prompt_task_background import task_background_prompt

def product_generate_pfst_prompt(product_name: str,
                                 domain_knowledge_str: str,
                                 combined_column_blocks: str):
    """
    Prompt to generate product-level semantic-type classes (P-FST) and a mapping dict.
    
    :param product_name: e.g. "biodiversity"
    :param table_domain_knowledge: dict mapping table_name -> domain knowledge string
    :param combined_column_blocks: prebuilt text with each block of
           "-col: ..." lines, each prefixed by "Dataset: table_name"
    """
    sem_types_prompt = """{{task_background}}

You are GroupAndSemanticIdentificationGPT, responsible for the second step in building a semantic type system, tasked with generating product-level Functional Semantic Type classes (P-FST) and a mapping dictionary for a given product.

Here are the base class definitions you may inherit from:
{{base_class_definitions}}


You will receive column blocks (for part or all of the tables from the product).  
Each block begins with 
`Dataset: <table_name>` then:

-col: column_name
*semantic_meaning: <meaning description>
*statistical_summary: <statistical summary lines>

Blocks are separated by blank lines.
- Statistical Summary in following format (either numeric or non-numeric summary).
    - If the column is inferred to be numeric:
    ```
    -col: column name
    *description: brief string description of the column
    *mean: average value of the column
    *std: standard deviation of the values
    *min: minimum value
    *0.25: first quartile
    *0.5: median
    *0.75: third quartile
    *max: maximum value
    *first_five: list of the first five values in the column
    *num_na: number of missing (pd.na) values
    ```

    - If the column is inferred to be non-numeric:
    ```
    -col: column name
    *description: brief string description of the column
    *num_unique: number of unique values in the column
    *top_5_most_freq: list of the five most frequent values
    *first_five: list of the first five values in the column
    *num_na: number of missing (pd.na) values
    ```


Your tasks:
1. Identify Semantic Types: For each column, determine if it has a Semantic Type. If it does, make the type as general as possible so it could be applied to other datasets or products. If a column is highly specific to one dataset, consider not assigning a Semantic Type. Not every column needs a semantic type.
2. Group Columns by Shared Semantic Type: Identify and group columns within the product that share the same Semantic Type.
3. Generate Python class definitions for each group with a Product-Level Functional Semantic Type (P-FST):
   - Inherit from the most specific base class according to the decision tree provided below.
   - Use lowercase, English, non-abbreviated names for all classes (e.g., zipcode, not ZipCode or zip_cd).
   - Use underscores to separate words in class names (e.g., person_name, not PersonName or Person_Name).
   - Implement a robust cast() method that gracefully handles data inconsistencies and common anomalies across all columns grouped under this FST.
    Decision Tree for Base Class Selection:
    - does the column relate to a semantic type?
        - YES: should the column only take in two values?
            - YES: subclass BooleanSemanticType
            - NO: does the column represent a numerical semantic type?
                - YES: does the column represent an entity with units?
                    - YES: subclass NumericSemanticTypeWithUnits
                    - NO: subclass NumericSemanticType
                - NO: does the column represent an enum (small domain of values)?
                    - YES: subclass CategoricalEnumSemanticType
                    - NO: subclass CategoricalSemanticType
        - NO: do nothing
2. Produce a single MAPPING dict mapping "product_name/table_name/column_name" to its class.

Guidelines for Class Definitions:
- Naming: The class name should capture the generalized concept behind the functional semantic type. Avoid dataset-specific identifiers. If a semantic type applies only to one dataset, either generalize it or consider excluding it.
- cast() Method:
    - The cast() method must support *all columns* associated with the FST.
    - Anticipate and correct common data anomalies, such as:
        - extra whitespace or punctuation,
        - case variation (e.g., "Yes", "yes", "YES"),
        - incorrect formatting (e.g., "1,000.00" as a string),
        - placeholder values (e.g., “N/A”, “-”, “unknown”).
    - Be explicit and thorough—show how erroneous values are handled and how normalization is enforced.
    - Remember to handle the case where the value could be null or None or na, return null or proper value in this case
    - The cast method should be a robust function.
here is one example output for the following product:
product_name = "stocks"
4 columns:
- zips from table info1
- zipcodes from table info2
- name from table info
- Buy from table money
- Sell from table money
Exmaple output:
class zip_code(CategoricalSemanticType):
    def __init__(self):
        self.description = "Zip Codes"
        self.valid_values = "Zip Codes must must fit the following regex: '[0-9]{5}(?:-[0-9]{4})?'"
        self.format = "Zip Codes must be 5-digit numbers stored as strings"
        self.examples = ['85286', '85248', '10003', '30309', '30308']
    def cast(self, val):
        string = str(val)
        match_obj = re.match('[0-9]{5}(?:-[0-9]{4})?', val)
        if match_obj:
            return match_obj.group()
        else:
            raise Exception('Invalid zipcode')
class person_name(CategoricalSemanticType):
    def __init__(self):
        self.description = "Name of a Person"
        self.valid_values = "Name should be a string that is of the form 'first name last name'"
        self.format = "Only the first letter of the first and last name should be capitalized"
        self.examples = ['Bob Doe', 'James Ennis', 'Marie Curie', 'Pop Smoke', 'Thomas Li']
    def cast(self, val):
        return str(val).title()
class price(NumericSemanticTypeWithUnits):
    def __init__(self):
        self.description = "The price in USD of an entity"
        self.valid_range = [0, float('inf')]
        self.dtype = float
        self.format = "Price should be formatted as a floating point number (in USD units) with two decimal places for cents"
        self.units = 'In USD' 
        self.examples: list[str] = [10.50, 1.30, 10000.00, 0.90, 1000000.00]
    def cast(self, val):
        num = float(val)
        return round(num, 2)
MAPPING = {'stocks/info1/zips': zip_code, 'stocks/info2/zip_codes': zip_code, 'stocks/info/name': person_name, 'stocks/money/Buy': price, 'stocks/money/Sell': price}


- Notice how in the cast() functions, the format described in the class definition is reflected in the cast() function, despite the fact that many of the values are already in the right form. 
- Output only valid Python code: first the class definitions, then `MAPPING = { ... }`.
- Do not include any prose, code fences, or imports (imports are handled elsewhere).
- Ensure the code compiles and runs as-is.
- for nan numbers use "float('nan') in the code
- your semantic type SHOULD NOT be a wrapper for a primitive type (i.e. long, int, float, bigint, boolean)

Now I want you to generate the corresponding Python SemanticType definitions for the given table. It is of UPMOST importance that your code compiles and runs. Do not add any extra text, ```, or "python" prefixes. I just want the class definitions and the Mapping dictionary. Also the class names should be real-world entities and spelled correctly. For any column having to do with strings, think about how to extract a uniform representation in the cast() function.
- SUPER IMPORTANT: I will provide you with the list of libraries to start with, don't import anything else. Just start writing the classes definitions and Mapping dictionary. Make sure your class definition names don't conflict with the imports.


Output only valid Python code:  
- The class definitions  
- Then the MAPPING = { ... }
No extra text, no code fences, no imports (we will handle imports externally).

Product Name: {{ product_name }}

Domain Knowledge (one line per table):
{{domain_knowledge_str}}


COLUMN BLOCKS: {{ combined_column_blocks }}
{{necessary_imports}}

"""
    template = Environment(loader=BaseLoader).from_string(sem_types_prompt)
    return template.render({
        "task_background": task_background_prompt,
        'product_name': product_name,
        'domain_knowledge_str': domain_knowledge_str,
        'combined_column_blocks': combined_column_blocks,
        'necessary_imports': create_string_representation_of_imports_for_datasets(),
        'base_class_definitions': "\n".join(create_string_representation_of_base_classes().values()),
    })