task_background_prompt = """There is a dataset universe containing a wide range of products. Each product is composed of multiple tables that are contextually related. Within each table, there are many columns.

Our goal is to build a Semantic Type system for this dataset universe. Each column can be associated with a Semantic Type.

Semantic Types are specialized data types that embed semantic context, adding meaningful constraints and structure. They ensure data adheres to fixed formats and value sets, maintaining integrity, interoperability, and understanding.

For example, consider ZipCodes:
- Locational Context: Represents geographic areas.
- Format Constraint: 5-character string.
- Value Restriction: Only real-world valid zip codes.

We build the Semantic Type system in three steps:

Step 1: Table-Level Semantic Extraction
Extract the semantic meaning for each column and relevant contextual knowledge for the table.

Step 2: Product-Level Functional Semantic Type Generation
Consolidate semantically similar columns across tables within a product and generate product-level Functional Semantic Types (FSTs). These FSTs generalize the behavior and constraints of similar columns, capturing product-specific semantics (e.g., “HarvardStudentID” across multiple Harvard-related tables).

Step 3: General Semantic Type Abstraction and Ontology Construction
Cluster and abstract product-level FSTs into General Semantic Types (GSTs) that are reusable across products. These general types form a hierarchical semantic ontology that supports reasoning, sharing, and enforcement across the entire dataset universe (e.g., “StudentIdentifier” as a parent type of “HarvardStudentID” and “MITStudentID”).
"""