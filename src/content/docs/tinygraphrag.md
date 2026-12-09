---
title: "Tiny GraphRAG: Build a Graph-Based RAG System from Scratch"
description: "Hand-build a GraphRAG system: extract entities and triplets with an LLM, load them into Neo4j, detect communities with Leiden, and query locally and globally."
---

## Project Motivation

As large model technology keeps developing, people pay more and more attention to the hallucination problem of large models. When a large model generates text, it is often disturbed and gives unreal or unreasonable content. At the same time, updating the knowledge inside a large model is hard, and the update cost is high. RAG technology appeared to solve this problem. By recalling reference text, RAG gives the large model enough background knowledge before it answers a user question. However, RAG also has some defects. For an implementation of RAG, see the tiny-rag project in tiny-universe.

RAG has problems in its chunking strategy. Take the text below as an example:

```
chunk 1
Xiao Ming's grandfather is called Lao Ming

chunk 2
Xiao Ming's grandfather is a carpenter

chunk 3
Xiao Ming's grandfather...
```

Suppose we want to ask: "What is the name of the carpenter that Xiao Ming knows?" Clearly, the answer needs two chunks. We can predict that the relevance score of chunk 2 will be quite high, but its contribution to the answer is low. The truly key chunk 1 may fail to be recalled. The reason is that the chunking strategy badly breaks the semantic continuity of the document. Some work already tries to solve this problem, such as the late chunking strategy from Jina AI. GraphRAG is also a good solution to this problem.

RAG also faces a harder problem: the query of global information. Suppose we have a document, and we want to "query all information about Xiao Ming's family in the document". This is also a major challenge. This information may exist in many places, so chunk-based retrieval is very difficult. It may also involve complex reasoning. Some work already proposes the Agentic RAG strategy to try to solve this. GraphRAG also provides its own solution: pre-cluster information through community clustering in the graph, and use it to answer the user.

**Note that due to space limits, we cannot show the whole implementation process. But we will explain every necessary step and the thinking behind it. From this content you can quickly understand how to implement a GraphRAG system. If you have more time, I still suggest you read the complete code.**

**Since we do not show the complete implementation, I suggest the reader writes the code in the tutorial and thinks about how to complete the rest. You can always check my implementation to help you understand.**

## Prerequisites

Next, we will guide you to implement a complex GraphRAG system from 0. First, we will complete some basic preparation.

### 1. Implement the LLM Module

First we need to implement the LLM module. This is the most basic module in the system. We will use large models for document cleaning, information extraction, and other work. We can say that part of the essence of GraphRAG is to use a large model to preprocess document information, so that later retrieval is easy. Here we use the zhipuai api to implement it.

```python
from abc import ABC, abstractmethod
from typing import Any, Optional

class BaseLLM(ABC):
    """Interface for large language models.

    Args:
        model_name (str): The name of the language model.
        model_params (Optional[dict[str, Any]], optional): Additional parameters passed to the model when text is sent to it. Defaults to None.
        **kwargs (Any): Arguments passed to the model when for the class is initialised. Defaults to None.
    """

    def __init__(
        self,
        model_name: str,
        model_params: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ):
        self.model_name = model_name
        self.model_params = model_params or {}

    @abstractmethod
    def predict(self, input: str) -> str:
        """Sends a text input to the LLM and retrieves a response.

        Args:
            input (str): Text sent to the LLM

        Returns:
            str: The response from the LLM.
        """
```

The code above is an abstract interface for calling a large model. It helps us unify the format of large model calls. We inherit this base class and implement the interface for calling a large model.

```python
from zhipuai import ZhipuAI
from typing import Any, Optional
from .base import BaseLLM


class zhipuLLM(BaseLLM):
    """Implementation of the BaseLLM interface using zhipuai."""

    def __init__(
        self,
        model_name: str,
        api_key: str,
        model_params: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ):
        super().__init__(model_name, model_params, **kwargs)
        self.client = ZhipuAI(api_key=api_key)

    def predict(self, input: str) -> str:
        """Sends a text input to the zhipuai model and retrieves a response.

        Args:
            input (str): Text sent to the zhipuai model

        Returns:
            str: The response from the zhipuai model.
        """
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": input}],
        )
        return response.choices[0].message.content
```

After we finish the setup, we can test it by calling the predict method.

```python
llm = zhipuLLM(model_name="....", api_key="...")
print(llm.predict("Hello, how are you?"))
```

When you see the LLM reply correctly, this module is done.

### 2. Implement the Embedding Module

Besides calling a large model, we also need to implement the Embedding module. The Embedding module turns text into vectors. We will use vectors to represent information in the document. The benefit is that we can measure the similarity between a document and a query through vector similarity. Then we can recall the documents that best help answer the user question.

Building the Embedding module is similar to building the LLM module.

```python
from abc import ABC, abstractmethod
from typing import List, Any, Optional


class BaseEmb(ABC):
    def __init__(
        self,
        model_name: str,
        model_params: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ):
        self.model_name = model_name
        self.model_params = model_params or {}

    @abstractmethod
    def get_emb(self, input: str) -> List[float]:
        """Sends a text input to the embedding model and retrieves the embedding.

        Args:
            input (str): Text sent to the embedding model

        Returns:
            List[float]: The embedding vector from the model.
        """
        pass

from zhipuai import ZhipuAI
from typing import List
from .base import BaseEmb


class zhipuEmb(BaseEmb):
    def __init__(self, model_name: str, api_key: str, **kwargs):
        super().__init__(model_name=model_name, **kwargs)
        self.client = ZhipuAI(api_key=api_key)

    def get_emb(self, text: str) -> List[float]:
        emb = self.client.embeddings.create(
            model=self.model_name,
            input=text,
        )
        return emb.data[0].embedding
```

After we finish the setup, we can test it by calling the get_emb method.

```python
emb = zhipuEmb(model_name="....", api_key="...")
print(emb.get_emb("Hello, how are you?"))
```

When you see the Embedding output a correct vector, this module is done.

### 3. Implement the Interaction with Neo4j

To store data, we also need to prepare a graph database in advance. We will use it for graph storage and query, and for some necessary graph algorithms. We choose Neo4j as the graph database. Neo4j is a graph-based database, so graph storage and query are easy. Neo4j also provides rich graph algorithms, so graph analysis is easy.

We use the neo4j library provided by Neo4j to interact with Neo4j.

```python
from neo4j import GraphDatabase

driver = GraphDatabase.driver(
            url, auth=(username, password)
        )  # Create the Neo4j database driver
```

After we set up the database driver, we can run Cypher queries with the method below. Cypher is the query language of Neo4j, similar to SQL. Almost all our later operations use Cypher queries.

```python
with driver.session() as session:
    result = session.run("MATCH (n) RETURN n") # Query all nodes in the graph
    for record in result:
        print(record)
```

## Core Implementation

The main flow of GraphRAG is shown in the figure:

<img src="/images/tinygraphrag/images/workflow.webp" alt="workflow" width="781" height="861" />

First, let us sort out the working flow of GraphRAG. A core idea of GraphRAG is that we need to turn the document content provided by the user into triplets to build a knowledge graph. Then, at retrieval time, information about the same entity is gathered together. Take the query "What is Xiao Ming's personal information?" as an example. In traditional RAG, this kind of query needs to recall many text segments, and it has problems such as incomplete recall and redundant information. With a graph database, we can directly recall the key entity Xiao Ming and the edges and nodes connected to Xiao Ming to answer the user question. So the problem is solved.

So the first step is to build the data preprocessing module. The data preprocessing module is mainly responsible for cleaning the raw data, splitting it, recognizing entities, and extracting relations. It turns unstructured data into a structured graph data format.

### Data Preprocessing

First, we need to read the document the user uploaded. This step is quite simple. We can use the file processing api built into python to read the file content.

```python
with open(filepath, "r", encoding="utf-8") as f:
    content = f.read()
```

After reading, we need to parse the document content. The main goal of this step is to obtain triplets. The raw document content may be longer than the maximum input length of our LLM. So we need to split the document content into chunks, then send each chunk into the LLM for parsing to get triplets.

First, we split the document. The strategy is a sliding window. We split the document content into multiple segments. Each segment has length segment_length, and adjacent segments overlap by overlap_length.

```python
def split_text(self,file_path:str, segment_length=300, overlap_length=50) -> Dict:
        """
        Split a text file into multiple segments. Each segment has length segment_length,
        and adjacent segments overlap by overlap_length.

        Args:
        - file_path: The path of the text file
        - segment_length: The length of each segment, default 300
        - overlap_length: The overlap length between adjacent segments, default 50

        Returns:
        - A dictionary containing segment IDs and segment contents
        """
        chunks = {}  # Dictionary used to store segments
        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()  # Read the file content

        text_segments = []  # List used to store the split text segments
        start_index = 0  # Initialize the start index

        # Split the text in a loop until the remaining text is too short to form a new segment
        while start_index + segment_length <= len(content):
            text_segments.append(content[start_index : start_index + segment_length])
            start_index += segment_length - overlap_length  # Update the start index, accounting for the overlap length

        # Handle the remaining text, if the remaining text length is less than segment_length but greater than 0
        if start_index < len(content):
            text_segments.append(content[start_index:])

        # Generate a unique ID for each segment and store it in the dictionary
        for segment in text_segments:
            chunks.update({compute_mdhash_id(segement, prefix="chunk-"): segement})

        return chunks
```

After chunking, we parse each chunk with the LLM to get triplets. The LLM is prompted to extract key entities from each text chunk and the relations between them. The LLM is first prompted to extract the entities in the text and generate concise descriptive text for the entities. Then, based on the entities in the current text chunk, the LLM is prompted to extract the relations between these entities from the text, also with concise descriptive text. Take the text chunk below as an example:

```
In the latest study, we explored the potential of machine learning algorithms for disease prediction. We used support vector machines and random forest algorithms to analyze medical data. The results showed that these models performed well in predicting disease risk through feature selection and cross-validation. In particular, the random forest model showed better performance in dealing with overfitting problems. In addition, we discussed the application of deep learning in medical image analysis.
```

The LLM is guided to extract the information below:

Entity support vector machine, described as: "A supervised learning model used for classification and regression tasks, particularly effective in high-dimensional spaces."

Entity random forest algorithm, described as: "An ensemble learning method that builds multiple decision trees and merges them together to get a more accurate and stable prediction, often used to reduce overfitting.

Relation between entities: support vector machine and random forest algorithm, relation described as: "The random forest algorithm performs better than the support vector machine in dealing with overfitting problems."

These prompts can be customized for the specific domain of the corpus. For example, you can choose a few representative examples from the domain as context. This improves the extraction accuracy and semantic understanding of the LLM.

We define the basic structure of an entity as follows:

```python
class Entity:
    name: str
    desc: str
    chunks_id: list
    entity_id: str
```

Here name is the name of the entity, such as "Xiao Ming" or "random forest algorithm".
desc is the description of the entity, such as "Xiao Ming is a student at Peking University" or "the random forest algorithm is an ensemble learning method in machine learning".
chunks_id is the text chunk ID that the entity belongs to.
entity_id is the unique ID of the entity.

The prompt used to extract entities is below:

```python
GET_ENTITY = """
## Goal

You are an experienced machine learning teacher.
You need to identify the key concepts related to machine learning that the article requires students to master. For each concept, provide a brief description that explains its relevance and importance in the context of the article.

## Example

article:
"In the latest study, we explored the potential of using machine learning algorithms for disease prediction. We used support vector machines (SVM) and random forest algorithms to analyze medical data. The results showed that these models performed well in predicting disease risk through feature selection and cross-validation. In particular, the random forest model showed better performance in dealing with overfitting problems. In addition, we discussed the application of deep learning in medical image analysis."

response:
<concept>
    <name>Support Vector Machine (SVM)</name>
    <description>A supervised learning model used for classification and regression tasks, particularly effective in high-dimensional spaces.</description>
</concept>
<concept>
    <name>Random Forest Algorithm</name>
    <description>An ensemble learning method that builds multiple decision trees and merges them together to get a more accurate and stable prediction, often used to reduce overfitting.</description>
</concept>
<concept>
    <name>Feature Selection</name>
    <description>The process of selecting a subset of relevant features for use in model construction, crucial for improving model performance and reducing complexity.</description>
</concept>
<concept>
    <name>Overfitting</name>
    <description>A common issue where a model learns the details and noise in the training data to the extent that it negatively impacts the model's performance on new data.</description>
</concept>
<concept>
    <name>Deep Learning</name>
    <description>A subset of machine learning that uses neural networks with many layers to model complex patterns in large datasets, often applied in image and speech recognition tasks.</description>
</concept>

## Format

Wrap each concept in the HTML tag <concept>, and include the name of the concept in the <name> tag and its description in the <description> tag.

## Article

{text}

## Your response
"""

```

After we receive the reply from the LLM, we need to parse it further to get usable entity data. In the prompt above, we ask the LLM to reply in HTML format. So we need to extract the content inside the specified tags. We use regular expressions for this step.

```python
def get_text_inside_tag(html_string: str, tag: str):
    # html_string is the text to parse, tag is the tag to find
    pattern = f"<{tag}>(.*?)<\/{tag}>"
    try:
        result = re.findall(pattern, html_string, re.DOTALL)
        return result
    except SyntaxError as e:
        raise ("Json Decode Error: {error}".format(error=e))

def get_entity(self, text: str, chunk_id: str) -> List[Dict]:
        """
        Extract entities from the given text, and generate a unique ID and description for each entity.

        Args:
        - text: The input text
        - chunk_id: The ID of the text chunk

        Returns:
        - A list containing the extracted entity information
        """
        # Use the language model to predict entity information
        data = self.llm.predict(GET_ENTITY.format(text=text))
        concepts = []  # List used to store the extracted entity information

        # Extract entity information from the prediction result
        for concept_html in get_text_inside_tag(data, "concept"):
            concept = {}
            concept["name"] = get_text_inside_tag(concept_html, "name")[0].strip()
            concept["description"] = get_text_inside_tag(concept_html, "description")[
                0
            ].strip()
            concept["chunks id"] = [chunk_id]
            concept["entity id"] = compute_mdhash_id(
                concept["description"], prefix="entity-"
            )
            concepts.append(concept)

        return concepts
```

After we finish entity extraction, we use the extracted entity information to prompt the LLM to extract triplets based on these entities. The triplet extraction process is quite similar to entity extraction. We only need to slightly change the prompt and the information extraction step.

The prompt used to extract triplets is below:

```python
GET_TRIPLETS = """
## Goal
Identify and extract all the relationships between the given concepts from the provided text.
Identify as many relationships between the concepts as possible.
The relationship in the triple should accurately reflect the interaction or connection between the two concepts.

## Guidelines:
1. **Subject:** The first entity from the given entities.
2. **Predicate:** The action or relationship linking the subject to the object.
3. **Object:** The second entity from the given entities.

## Example:
1. Article :
    "Gaussian Processes are used to model the objective function in Bayesian Optimization"
   Given entities:
   [{{"name": "Gaussian Processes", "entity id": "entity-1", "description":"..."}}, {{"name": "Bayesian Optimization", "entity id": "entity-2", "description":"..."}}]
   Output:
   <triplet><subject>Gaussian Processes</subject><subject_id>entity-1</subject_id><predicate>are used to model the objective function in</predicate><object>Bayesian Optimization</object><object_id>entity-2</object_id></triplet>

2. Article :
    "Hydrogen is a colorless, odorless, non-toxic gas and is the lightest and most abundant element in the universe. Oxygen is a gas that supports combustion and is widely present in the Earth's atmosphere. Water is a compound made up of hydrogen and oxygen, with the chemical formula H2O."
    Given entities:
    [{{"name": "Hydrogen", "entity id": "entity-3", "description":"..."}}, {{"name": "Oxygen", "entity id": "entity-4", "description":"..."}}, {{"name": "Water", "entity id": "entity-5", "description":"..."}}]
    Output:
    <triplet><subject>Hydrogen</subject><subject_id>entity-3</subject_id><predicate>is a component of</predicate><object>Water</object><object_id>entity-5</object_id></triplet>
3. Article :
    "John read a book on the weekend"
    Given entities:
    []
    Output:
    None

## Format:
For each identified triplet, provide:
**the entity should just from "Given Entities"**
<triplet><subject>[Entity]</subject><subject_id>[Entity ID]</subject_id><predicate>[The action or relationship]</predicate><object>[Entity]</object><object_id>[Entity ID]</object_id></triplet>

## Given Entities:
{entity}

### Article:
{text}

## Additional Instructions:
- Before giving your response, you should analyze and think about it sentence by sentence.
- Both the subject and object must be selected from the given entities and cannot change their content.
- If no relevant triplet involving both entities is found, no triplet should be extracted.
- If there are similar concepts, please rewrite them into a form that suits our requirements.

## Your response:
"""
```

When the large model replies with the triplets in the specified format, we use regular expressions to extract the content inside the specified tags, similar to entity parsing.

```python
def get_triplets(self, content, entity: list) -> List[Dict]:
        """
        Extract triplet information from the given content, and return a list containing this triplet information.

        Args:
        - content: The input content
        - entity: The entity list

        Returns:
        - A list containing the extracted triplet information
        """
        try:
            # Use the language model to predict triplet information
            data = self.llm.predict(GET_TRIPLETS.format(text=content, entity=entity))
            data = get_text_inside_tag(data, "triplet")
        except Exception as e:
            print(f"Error predicting triplets: {e}")
            return []

        res = []  # List used to store the extracted triplet information

        # Extract triplet information from the prediction result
        for triplet_data in data:
            try:
                subject = get_text_inside_tag(triplet_data, "subject")[0]
                subject_id = get_text_inside_tag(triplet_data, "subject_id")[0]
                predicate = get_text_inside_tag(triplet_data, "predicate")[0]
                object = get_text_inside_tag(triplet_data, "object")[0]
                object_id = get_text_inside_tag(triplet_data, "object_id")[0]
                res.append(
                    {
                        "subject": subject,
                        "subject_id": subject_id,
                        "predicate": predicate,
                        "object": object,
                        "object_id": object_id,
                    }
                )
            except Exception as e:
                print(f"Error extracting triplet: {e}")
                continue

        return res
```

Now we have finished triplet extraction and taken a solid step. Next, we need to import the extracted entity data and triplet data into the neo4j database. But before that, we still need one more step: entity disambiguation.

During entity and relation extraction, an element may appear in multiple documents, so it is detected and recorded many times, producing multiple instances. At the same time, the same entity may appear under different names in the document. When we build the knowledge graph, these instances are merged into a single node or edge in the graph, and their descriptions are summarized.

Some entities with the same name cannot be merged directly. If we do not handle this and import it directly into the knowledge graph, it may cause serious errors. For example, Apple Inc. and apple (the fruit) may be merged into one node in the knowledge graph. So we need entity disambiguation to reduce this problem.

Entity disambiguation can follow two ideas. The first is to require the large model to make the extracted entity names as unique as possible at extraction time. When triplet extraction is done, we can also use the large model to help with disambiguation, by checking the extracted content again to judge whether entity disambiguation is needed.

The specific method is: we check entities with the same name, use the large model to check the specific content of these entities, then the large model gives the list of entities that need to be merged. We integrate the corresponding information according to the reply of the large model.

The prompt used for entity disambiguation is below:

```python
ENTITY_DISAMBIGUATION = """
## Goal
Given multiple entities with the same name, determine if they can be merged into a single entity. If merging is possible, provide the transformation from entity id to entity id.

## Guidelines
1. **Entities:** A list of entities with the same name.
2. **Merge:** Determine if the entities can be merged into a single entity.
3. **Transformation:** If merging is possible, provide the transformation from entity id to entity id.

## Example
1. Entities:
   [
       {"name": "Entity A", "entity id": "entity-1", "description":"..."},
       {"name": "Entity A", "entity id": "entity-2", "description":"..."},
       {"name": "Entity A", "entity id": "entity-3", "description":"..."}
   ]

Your response should be:

<transformation>{"entity-2": "entity-1", "entity-3": "entity-1"}</transformation>


2. Entities:
   [
       {"name": "Entity B", "entity id": "entity-4", "description":"..."},
       {"name": "Entity C", "entity id": "entity-5", "description":"..."},
       {"name": "Entity B", "entity id": "entity-6", "description":"..."}
   ]

Your response should be:

<transformation>None</transformation>

## Output Format
Provide the following information:
- Transformation: A dictionary mapping entity ids to the final entity id after merging.

## Given Entities
{entities}

## Your response
"""
```

The large model replies to us and tells us which entities can be replaced by similar entities. For example, if entity 1 can be replaced by entity 2, the large model replies <transformation>{"entity-1": "entity-2"}</transformation>. With this dictionary structure, we can update the ID of every entity that needs to be replaced to the ID of the replacing entity.

```python
entity_names = list(set(entity["name"] for entity in all_entities))

if use_llm_deambiguation:
    entity_id_mapping = {}
    for name in entity_names:
        same_name_entities = [
            entity for entity in all_entities if entity["name"] == name
        ]
        transform_text = self.llm.predict(
            ENTITY_DISAMBIGUATION.format(same_name_entities)
        )
        entity_id_mapping.update(
            get_text_inside_tag(transform_text, "transform")
        )
else:
    entity_id_mapping = {}
    for entity in all_entities:
        entity_name = entity["name"]
        if entity_name not in entity_id_mapping:
            entity_id_mapping[entity_name] = entity["entity id"]

for entity in all_entities:
    entity["entity id"] = entity_id_mapping.get(
        entity["name"], entity["entity id"]
    )

triplets_to_remove = [
    triplet
    for triplet in all_triplets
    if entity_id_mapping.get(triplet["subject"], triplet["subject_id"]) is None
    or entity_id_mapping.get(triplet["object"], triplet["object_id"]) is None
]

updated_triplets = [
    {
        **triplet,
        "subject_id": entity_id_mapping.get(
            triplet["subject"], triplet["subject_id"]
        ),
        "object_id": entity_id_mapping.get(
            triplet["object"], triplet["object_id"]
        ),
    }
    for triplet in all_triplets
    if triplet not in triplets_to_remove
]
all_triplets = updated_triplets
```

After entity disambiguation, we can start to merge the information of the same entity. We update the entity IDs in the triplets to the disambiguated IDs. Then we merge the description information of the same entity and the text chunk IDs they belong to.

```python
entity_map = {}

for entity in all_entities:
    entity_id = entity["entity id"]
    if entity_id not in entity_map:
        entity_map[entity_id] = {
            "name": entity["name"],
            "description": entity["description"],
            "chunks id": [],
            "entity id": entity_id,
        }
    else:
        entity_map[entity_id]["description"] += " " + entity["description"]

    entity_map[entity_id]["chunks id"].extend(entity["chunks id"])
```

The entity information we finally get is shown in the figure. The embedding information and community id information will be explained later.

<img src="/images/tinygraphrag/images/entities.webp" alt="entities" width="2451" height="1420" />

Now we have finished all the preparation work before importing triplets. Next we can import entities and triplets into the Neo4j database.

We implement triplet import with Cypher statements.

```python
query = (
        "MERGE (a:Entity {name: $subject_name, description: $subject_desc, chunks_id: $subject_chunks_id, entity_id: $subject_entity_id}) "
        "MERGE (b:Entity {name: $object_name, description: $object_desc, chunks_id: $object_chunks_id, entity_id: $object_entity_id}) "
        "MERGE (a)-[r:Relationship {name: $predicate}]->(b) "
        "RETURN a, b, r"
    )
```

The statement above creates entity a, entity b, and the relation r between them in Neo4j. We put the extracted triplet information into this Cypher statement. Then, through the neo4j driver, we can run this statement in neo4j and import the triplet.

```python
def create_triplet(self, subject: dict, predicate, object: dict) -> None:
    """
    Create a triplet and store it in the Neo4j database.

    Args:
    - subject: The dictionary of the subject entity, containing name, description, chunk ID, and entity ID
    - predicate: The relation name
    - object: The dictionary of the object entity, containing name, description, chunk ID, and entity ID

    Returns:
    - The query result
    """
    # Define the Cypher query, used to create or merge entity nodes and relations
    query = (
        "MERGE (a:Entity {name: $subject_name, description: $subject_desc, chunks_id: $subject_chunks_id, entity_id: $subject_entity_id}) "
        "MERGE (b:Entity {name: $object_name, description: $object_desc, chunks_id: $object_chunks_id, entity_id: $object_entity_id}) "
        "MERGE (a)-[r:Relationship {name: $predicate}]->(b) "
        "RETURN a, b, r"
    )

    # Run the query using the database session
    with self.driver.session() as session:
        result = session.run(
            query,
            subject_name=subject["name"],
            subject_desc=subject["description"],
            subject_chunks_id=subject["chunks id"],
            subject_entity_id=subject["entity id"],
            object_name=object["name"],
            object_desc=object["description"],
            object_chunks_id=object["chunks id"],
            object_entity_id=object["entity id"],
            predicate=predicate,
        )

    return

for triplet in all_triplets:
    subject_id = triplet["subject_id"]
    object_id = triplet["object_id"]

    subject = entity_map.get(subject_id)
    object = entity_map.get(object_id)
    if subject and object:
        self.create_triplet(subject, triplet["predicate"], object)
```

The imported graph is shown in the figure:

<img src="/images/tinygraphrag/images/graph.webp" alt="graph" width="1247" height="1151" />

After the import, we have built a knowledge graph extracted from the document content. But this graph can only handle questions about one or a few entities. For global questions, such as "How many people are in Xiao Ming's family", the current graph cannot give an answer. So we still need community clustering. We cluster the nodes in the graph to handle global questions.

### Community Clustering Overview

First, let us discuss global queries. What features do the information they need have? Take "How many people are in Xiao Ming's family" as an example. We can predict that we need to recall a subgraph centered on Xiao Ming and expanded by N hops. Many global queries can be solved with a similar idea. The difference is only the size of N. Take a more complex query: "Describe the relationship between Da Qiao and Cao Cao". We can answer the corresponding information by querying the relations and entities near these two entities. So in TinyGraphRAG we pre-cluster these entities and relations with a clustering algorithm to form communities. We use the community information as a reference when answering global questions. Imagine that we successfully clustered the community about "Da Qiao and Cao Cao". Then, when the user asks "Describe the relationship between Da Qiao and Cao Cao", we can recall the answer directly from the community without a complex graph search.

There are many community detection algorithms today. In TinyGraphRAG, we choose the hierarchical Leiden community detection algorithm. It builds a community hierarchy recursively: first it identifies the initial communities in the whole graph, then it runs sub-community detection inside each community, until no further division is possible. This forms leaf-level communities.

The hierarchical Leiden algorithm mainly has three phases:

(1) Node aggregation: With a fixed community partition, try to move each node to the community of a neighbor node, to improve the overall modularity.

(2) Community refinement: Locally partition each community to make sure all nodes in the subgraph of each community are connected. This prevents disconnected communities.

(3) Graph aggregation: Build a new hypergraph, treat each community as a super node, and repeat the first step. This forms a recursive community hierarchy.

Modularity measures how "good" the current community partition is compared to a random partition. It is defined as:

$$
Q = \frac{1}{2m} \sum_{i,j} \left[ A_{ij} - \gamma \frac{k_i k_j}{2m} \right] \delta(c_i, c_j)
$$

Here, $ A_{ij} $ is the weight of the edge between node $ i $ and node $ j $; $ \gamma $ is the resolution parameter, which controls the community size, with a default of 1.

$ k_i $ is the degree of node $ i $ (the total edge weight); $ m $ is half of the total weight of all edges in the graph (that is, $ m = \frac{1}{2} \sum_{i,j} A_{ij} $); $ c_i $ is the community number that node $ i $ belongs to; $ \delta(c_i, c_j) $ is 1 when $ i $ and $ j $ belong to the same community, and 0 otherwise.

In this article, we use the hierarchical Leiden algorithm package provided by the Neo4j GDS library to detect communities in the extracted knowledge graph. This gives community information that contains nodes and relations. During community detection, the resolution parameter $ \gamma $ in modularity is not fixed. Specifically, at lower levels, the value of $ \gamma $ gradually decreases. This encourages the algorithm to divide more sub-communities inside the current community, so the community structure becomes more detailed.

After the community partition is done, we generate a report-like summary for each community in the community hierarchy. This process supports structural understanding of large datasets. It provides a semantic overview that does not depend on a specific query, and it helps users quickly grasp the whole picture of each topic in the corpus.

For example, a user can browse the community summaries of one level to find topics of interest, and then read the reports of lower communities for finer information. These summaries have independent meaning, but this article mainly focuses on their use as part of the graph index mechanism when answering global queries.

The summary generation uses a template method. It gradually fills the summaries of the nodes, edges, and their claims into the community summary template. The community summaries of lower levels serve as the basis for generating the summaries of upper communities. The specific steps are:

(1) For leaf-level communities, the summaries of the nodes and edges extracted from the graph are sorted and added to the LLM context window by priority. The sorting rule is: sort in descending order by the overall measure (that is, the salience) of the source node and target node of the edge. Add the source node description, the target node description, and the edge description in order.

(2) For higher-level communities, if all element summaries fit inside the token limit of the context window, then summarize all element summaries with the method for leaf-level communities. Otherwise, sort the sub-communities in descending order by the token count of their summaries, and gradually replace the longer element summaries with shorter sub-community summaries, until the whole summary fits the context window limit.

The theory stops here. Next we implement the features above step by step.

### Community Detection Implementation

After we understand the community detection algorithm we use, the implementation is actually quite simple. Since neo4j provides the GDS library, we only need to call the hierarchical Leiden algorithm package in the GDS library.

The community detection algorithm is below:

```python
def detect_communities(self) -> None:
    query = """
    CALL gds.graph.project(
        'graph_help',
        ['Entity'],
        {
            Relationship: {
                orientation: 'UNDIRECTED'
            }
        }
    )
    """
    with self.driver.session() as session:
        result = session.run(query)

    query = """
    CALL gds.leiden.write('graph_help', {
        writeProperty: 'communityIds',
        includeIntermediateCommunities: True,
        maxLevels: 10,
        tolerance: 0.0001,
        gamma: 1.0,
        theta: 0.01
    })
    YIELD communityCount, modularity, modularities
    """
    with self.driver.session() as session:
        result = session.run(query)
        for record in result:
            print(
                f"Number of communities: {record['communityCount']}, modularity: {record['modularity']}"
            )
        session.run("CALL gds.graph.drop('graph_help')")
```

After community detection, we add the community property that each node belongs to. Clearly, the same node may belong to different communities, so communityIds here is actually a list.

After community detection, we generate a schema for the communities. This schema contains the community hierarchy, the nodes in each community, the edges, and other information. We store the community information as a separate structure.

```python
def gen_community_schema(self) -> dict[str, dict]:
    results = defaultdict(
        lambda: dict(
            level=None,
            title=None,
            edges=set(),
            nodes=set(),
            chunk_ids=set(),
            sub_communities=[],
        )
    )

    with self.driver.session() as session:
        # Fetch community data
        result = session.run(
            f"""
            MATCH (n:Entity)
            WITH n, n.communityIds AS communityIds, [(n)-[]-(m:Entity) | m.entity_id] AS connected_nodes
            RETURN n.entity_id AS node_id,
                    communityIds AS cluster_key,
                    connected_nodes
            """
        )

        max_num_ids = 0
        for record in result:
            for index, c_id in enumerate(record["cluster_key"]):
                node_id = str(record["node_id"])
                level = index
                cluster_key = str(c_id)
                connected_nodes = record["connected_nodes"]

                results[cluster_key]["level"] = level
                results[cluster_key]["title"] = f"Cluster {cluster_key}"
                results[cluster_key]["nodes"].add(node_id)
                results[cluster_key]["edges"].update(
                    [
                        tuple(sorted([node_id, str(connected)]))
                        for connected in connected_nodes
                        if connected != node_id
                    ]
                )
        for k, v in results.items():
            v["edges"] = [list(e) for e in v["edges"]]
            v["nodes"] = list(v["nodes"])
            v["chunk_ids"] = list(v["chunk_ids"])
        for cluster in results.values():
            cluster["sub_communities"] = [
                sub_key
                for sub_key, sub_cluster in results.items()
                if sub_cluster["level"] > cluster["level"]
                and set(sub_cluster["nodes"]).issubset(set(cluster["nodes"]))
            ]

    return dict(results)
```

### Community Summary Generation

After community clustering, we generate a summary for each community based on the content of the nodes inside it. The summary reflects the core content of the community. This step is easy to understand. We only need to use the LLM to read the descriptions of the nodes and relations in the community, and then summarize them. But note that this article uses a fairly direct idea for summaries: every community's information is imported into the LLM so it generates a summary. A better method is to generate community summaries from the bottom up. A too-large community may exceed the token limit of the LLM. The bottom-up method lets us skip sub-communities whose summaries are already generated, and directly use the sub-community summary as the description of part of the nodes. This minimizes token use.

````python
def generate_community_report(self):
    communities_schema = self.read_community_schema()
    for community_key, community in tqdm(
        communities_schema.items(), desc="generating community report"
    ):
        community["report"] = self.gen_single_community_report(community)
    with open(self.community_path, "w", encoding="utf-8") as file:
        json.dump(communities_schema, file, indent=4)
    print("All community report has been generated.")

def gen_single_community_report(self, community: dict):
    nodes = community["nodes"]
    edges = community["edges"]
    nodes_describe = []
    edges_describe = []
    for i in nodes:
        node = self.get_node_by_id(i)
        nodes_describe.append({"name": node["name"], "desc": node["description"]})
    for i in edges:
        edge = self.get_edges_by_id(i[0], i[1])
        edges_describe.append(
            {"source": edge["src"], "target": edge["tar"], "desc": edge["r"]}
        )
    nodes_csv = "entity,description\n"
    for node in nodes_describe:
        nodes_csv += f"{node['name']},{node['desc']}\n"
    edges_csv = "source,target,description\n"
    for edge in edges_describe:
        edges_csv += f"{edge['source']},{edge['target']},{edge['desc']}\n"
    data = f"""
    Text:
    -----Entities-----
    ```csv
    {nodes_csv}
    ```
    -----Relationships-----
    ```csv
    {edges_csv}
    ```
    """
    prompt = GEN_COMMUNITY_REPORT.format(input_text=data)
    report = self.llm.predict(prompt)
    return report
````

We read the descriptions of the nodes and edges inside each community, organize them, and import them into the LLM so it generates a community summary. The community summary mainly contains the community name, the community summary, and the key information to note inside the community. After the processing above, we get the main information inside the clustered communities. The prompt we use is below:

````python
GEN_COMMUNITY_REPORT = """
## Role
You are an AI assistant that helps a human analyst to perform general information discovery.
Information discovery is the process of identifying and assessing relevant information associated with certain entities (e.g., organizations and individuals) within a network.

## Goal
Write a comprehensive report of a community.
Given a list of entities that belong to the community as well as their relationships and optional associated claims. The report will be used to inform decision-makers about information associated with the community and their potential impact.
The content of this report includes an overview of the community's key entities, their legal compliance, technical capabilities, reputation, and noteworthy claims.

## Report Structure

The report should include the following sections:

- TITLE: community's name that represents its key entities - title should be short but specific. When possible, include representative named entities in the title.
- SUMMARY: An executive summary of the community's overall structure, how its entities are related to each other, and significant information associated with its entities.
- DETAILED FINDINGS: A list of 5-10 key insights about the community. Each insight should have a short summary followed by multiple paragraphs of explanatory text grounded according to the grounding rules below. Be comprehensive.

Return output as a well-formed JSON-formatted string with the following format:
{{
"title": <report_title>,
"summary": <executive_summary>,
"findings": [
{{
"summary":<insight_1_summary>,
"explanation": <insight_1_explanation>
}},
{{
"summary":<insight_2_summary>,
"explanation": <insight_2_explanation>
}}
...
]
}}

## Grounding Rules
Do not include information where the supporting evidence for it is not provided.

## Example Input
-----------
Text:


Entities:

```csv
entity,description
VERDANT OASIS PLAZA,Verdant Oasis Plaza is the location of the Unity March
HARMONY ASSEMBLY,Harmony Assembly is an organization that is holding a march at Verdant Oasis Plaza
\```

Relationships:

```csv
source,target,description
VERDANT OASIS PLAZA,UNITY MARCH,Verdant Oasis Plaza is the location of the Unity March
VERDANT OASIS PLAZA,HARMONY ASSEMBLY,Harmony Assembly is holding a march at Verdant Oasis Plaza
VERDANT OASIS PLAZA,UNITY MARCH,The Unity March is taking place at Verdant Oasis Plaza
VERDANT OASIS PLAZA,TRIBUNE SPOTLIGHT,Tribune Spotlight is reporting on the Unity march taking place at Verdant Oasis Plaza
VERDANT OASIS PLAZA,BAILEY ASADI,Bailey Asadi is speaking at Verdant Oasis Plaza about the march
HARMONY ASSEMBLY,UNITY MARCH,Harmony Assembly is organizing the Unity March
\```

\```
Output:
{{
"title": "Verdant Oasis Plaza and Unity March",
"summary": "The community revolves around the Verdant Oasis Plaza, which is the location of the Unity March. The plaza has relationships with the Harmony Assembly, Unity March, and Tribune Spotlight, all of which are associated with the march event.",
"findings": [
{{
"summary": "Verdant Oasis Plaza as the central location",
"explanation": "Verdant Oasis Plaza is the central entity in this community, serving as the location for the Unity March. This plaza is the common link between all other entities, suggesting its significance in the community. The plaza's association with the march could potentially lead to issues such as public disorder or conflict, depending on the nature of the march and the reactions it provokes."
}},
{{
"summary": "Harmony Assembly's role in the community",
"explanation": "Harmony Assembly is another key entity in this community, being the organizer of the march at Verdant Oasis Plaza. The nature of Harmony Assembly and its march could be a potential source of threat, depending on their objectives and the reactions they provoke. The relationship between Harmony Assembly and the plaza is crucial in understanding the dynamics of this community."
}},
{{
"summary": "Unity March as a significant event",
"explanation": "The Unity March is a significant event taking place at Verdant Oasis Plaza. This event is a key factor in the community's dynamics and could be a potential source of threat, depending on the nature of the march and the reactions it provokes. The relationship between the march and the plaza is crucial in understanding the dynamics of this community."
}},
{{
"summary": "Role of Tribune Spotlight",
"explanation": "Tribune Spotlight is reporting on the Unity March taking place in Verdant Oasis Plaza. This suggests that the event has attracted media attention, which could amplify its impact on the community. The role of Tribune Spotlight could be significant in shaping public perception of the event and the entities involved."
}}
]
}}

## Real Data
Use the following text for your answer. Do not make anything up in your answer.

Text:

{input_text}

The report should include the following sections:

- TITLE: community's name that represents its key entities - title should be short but specific. When possible, include representative named entities in the title.
- SUMMARY: An executive summary of the community's overall structure, how its entities are related to each other, and significant information associated with its entities.
- DETAILED FINDINGS: A list of 5-10 key insights about the community. Each insight should have a short summary followed by multiple paragraphs of explanatory text grounded according to the grounding rules below. Be comprehensive.

Return output as a well-formed JSON-formatted string with the following format:
{{
"title": <report_title>,
"summary": <executive_summary>,
"rating": <impact_severity_rating>,
"rating_explanation": <rating_explanation>,
"findings": [
{{
"summary":<insight_1_summary>,
"explanation": <insight_1_explanation>
}},
{{
"summary":<insight_2_summary>,
"explanation": <insight_2_explanation>
}}
...
]
}}

## Grounding Rules
Do not include information where the supporting evidence for it is not provided.

Output:
"""
````

Now we have finished the community part. Next, we will prepare the retrieval algorithm part.

### Node Embedding Generation

We cannot use the graph we have now for retrieval directly, because we have not generated embeddings for any component in the graph. Embeddings are one of the cores of the retrieval algorithm. We need to turn the original text information into vectors. Then we can use vector similarity to measure the similarity between texts, and judge which information best helps answer the user question.

Embedding generation is actually quite simple. We only need to call the embedding model api provided by zhipuai. We already mentioned the specific implementation above.

We traverse all nodes in the graph, generate an embedding for each node, and finally store the embedding in the embedding property of the node.

```python
 def add_embedding_for_graph(self):
    query = """
    MATCH (n)
    RETURN n
    """
    with self.driver.session() as session:
        result = session.run(query)
        for record in result:
            node = record["n"]
            description = node["description"]
            id = node["entity_id"]
            embedding = self.embedding.get_emb(description)
            # Update the node and add the new embedding property
            update_query = """
            MATCH (n {entity_id: $id})
            SET n.embedding = $embedding
            """
            session.run(update_query, id=id, embedding=embedding)
```

### Retrieval Algorithm Overview

The flow chart of the local query algorithm is shown below.

<img src="/images/tinygraphrag/images/local.webp" alt="local" width="709" height="289" />

The local query method mainly answers questions that focus on one or a few entities, such as "the life of Sun Wukong" or "the healing properties of cornflower". This method uses a series of steps to extract information closely related to the query from the knowledge graph and the original corpus. Then it builds an accurate context and finally generates a high-quality answer.

The system first turns the user query into a vector, to capture its semantic meaning. Then it computes the similarity between the entity node vectors in the knowledge graph and the query vector, and filters out the related entities whose similarity is above a threshold. After that, the system extracts the neighbor nodes and edges of these entities, and looks up the related content segments in the original text. Finally, it combines the related entities, neighbor nodes, and text segments into a local context window, and feeds it to the LLM to generate the answer.

The flow chart of the global query algorithm is shown below.

<img src="/images/tinygraphrag/images/global.webp" alt="global" width="804" height="521" />

The global query method suits more complex questions, especially queries with a strong structural need that span multiple knowledge graph communities, such as "the connection between Cao Cao and Da Qiao". This type of question is usually hard to solve by focusing on a single entity. It needs a more macro view and hierarchical information integration.

The whole flow is built around the community structure. The knowledge graph is organized into a multi-layer set of communities. Each community at each layer represents a set of semantically related entity nodes. Each community has a summary generated by the LLM that briefly outlines the main information of the community.

When handling this kind of query, the system first turns the user question into a vector representation, to capture its deep semantics. Then it compares this vector with the embeddings of all community summaries, and filters out the set of communities most related to the query. This filter is based on a similarity threshold, to keep only the regions closely related to the query.

Next, the system splits the summaries of these related communities into smaller text chunks. Each chunk is fed separately into the language model for processing. The model generates an intermediate response for each text chunk, identifies several key information points, and scores each information point to reflect its contribution to answering the question.

Then, based on the scores, the system picks the most important information points from all intermediate responses, and forms a high-quality global context. These information points span different communities, and form a knowledge core for complex queries.

Finally, this context, together with the original question, is fed into the language model to generate the final answer. In this way, a global query can cover a wide range of entities and relations. It can also integrate background information across communities, and provide a deeper, more integrated answer.

### Local Query Algorithm Implementation

As discussed above, first we need to turn the user query into vector form.

```python
query_emb = self.embedding.get_emb(query)
```

Next, we need to query the entities with the highest similarity to the user query. We traverse all nodes in the graph, compute their similarity to the user query, and return the k nodes with the highest similarity. Here neo4j actually provides a simpler implementation. My code is a bit clumsy. Interested readers can look up the implementation themselves.

```python
topk_similar_entities_context = self.get_topk_similar_entities(query_emb)

def get_topk_similar_entities(self, input_emb, k=1) -> List[Node]:
    res = []
    query = """
    MATCH (n)
    RETURN n
    """
    with self.driver.session() as session:
        result = session.run(query)
    for record in result:
        node = record["n"]
        if node["embedding"] is not None:
            similarity = cosine_similarity(input_emb, node["embedding"])
            node = Node(
                name=node["name"],
                desc=node["description"],
                chunks_id=node["chunks_id"],
                entity_id=node["entity_id"],
                similarity=similarity,
            )
            res.append(node)
    return sorted(res, key=lambda x: x.similarity, reverse=True)[:k]
```

After we get these nodes, we get the communities, relations, and text chunk information connected to these nodes, to answer the original user question.

```python

topk_similar_communities_context = self.get_communities(
    topk_similar_entities_context
)
topk_similar_relations_context = self.get_relations(
    topk_similar_entities_context, query
)
topk_similar_chunks_context = self.get_chunks(
    topk_similar_entities_context, query
)

def get_communities(self, nodes: List[Node]):
    communities_schema = self.read_community_schema()
    res = []
    nodes_ids = [i.entity_id for i in nodes]
    for community_id, community_info in communities_schema.items():
        if set(nodes_ids) & set(community_info["nodes"]):
            res.append(
                {
                    "community_id": community_id,
                    "community_info": community_info["report"],
                }
            )
    return res

def get_relations(self, nodes: List, input_emb):
    res = []
    for i in nodes:
        res.append(self.get_node_edgs(i))
    return res

def get_chunks(self, nodes, input_emb):
    chunks = []
    for i in nodes:
        chunks.append(self.get_node_chunks(i))
    return chunks
```

After we get this information, we organize it and feed it to the LLM to get a reply.

````python
return f"""
    -----Reports-----
    ```csv
    {topk_similar_communities_context}
    \```
    -----Entities-----
    ```csv
    {topk_similar_entities_context}
    \```
    -----Relationships-----
    ```csv
    {topk_similar_relations_context}
    \```
    -----Sources-----
    ```csv
    {topk_similar_chunks_context}
    \```
    """

def local_query(self, query):
    context = self.build_local_query_context(query)
    prompt = LOCAL_QUERY.format(query=query, context=context)
    response = self.llm.predict(prompt)
    return response

LOCAL_QUERY = """
## User Query
{query}
## Context
{context}
## Task
Based on given context, please provide a response to the user query.
## Your Response
"""
````

Now we have implemented the local query algorithm.

### Global Query Algorithm Implementation

As with the local query, first we need to turn the user query into vector form.

```python
query_emb = self.embedding.get_emb(query)
```

Since different levels of communities represent different sizes of topics, before a global query we often need to fix the query range first. If very large communities are involved, we must start from the large communities. So the global query has a parameter level, used to specify the query range. Communities that do not match the specified level are filtered out.

```python
def build_global_query_context(self, query, level=1):
    communities_schema = self.read_community_schema()
    candidate_community = {}
    points = []
    for communityid, community_info in communities_schema.items():
        if community_info["level"] < level:
            candidate_community.update({communityid: community_info})
    for communityid, community_info in candidate_community.items():
        points.extend(self.map_community_points(community_info["report"], query))
    points = sorted(points, key=lambda x: x[-1], reverse=True)
    return points
```

After community filtering, we need to process the information inside the communities further. A community has a lot of internal information. Some may be useful, and some may be harmful. So recalling community summaries directly is unwise. We choose to use the LLM to filter out the content related to the query from the community summary information, and their contribution scores. Finally we return this content in order of contribution. The judgment of contribution and the extraction of key points can both be done by the LLM.

```python
def map_community_points(self, community_info, query):
    points_html = self.llm.predict(
        GLOBAL_MAP_POINTS.format(context_data=community_info, query=query)
    )
    points = get_text_inside_tag(points_html, "point")
    res = []
    for point in points:
        try:
            score = get_text_inside_tag(point, "score")[0]
            desc = get_text_inside_tag(point, "description")[0]
            res.append((desc, score))
        except:
            continue
    return res

GLOBAL_MAP_POINTS = """
You are a helpful assistant responding to questions about data in the tables provided.


---Goal---

Generate a response consisting of a list of key points that responds to the user's question, summarizing all relevant information in the input data tables.

You should use the data provided in the data tables below as the primary context for generating the response.
If you don't know the answer or if the input data tables do not contain sufficient information to provide an answer, just say so. Do not make anything up.

Each key point in the response should have the following element:
- Description: A comprehensive description of the point.
- Importance Score: An integer score between 0-100 that indicates how important the point is in answering the user's question. An 'I don't know' type of response should have a score of 0.

The response should be HTML formatted as follows:


<point><description>"Description of point 1..."</description><score>score_value</score></point>
<point><description>"Description of point 2..."</description><score>score_value</score></point>


The response shall preserve the original meaning and use of modal verbs such as "shall", "may" or "will".
Do not include information where the supporting evidence for it is not provided.


---Data tables---

{context_data}

---User query---

{query}

---Goal---

Generate a response consisting of a list of key points that responds to the user's question, summarizing all relevant information in the input data tables.

You should use the data provided in the data tables below as the primary context for generating the response.
If you don't know the answer or if the input data tables do not contain sufficient information to provide an answer, just say so. Do not make anything up.

Each key point in the response should have the following element:
- Description: A comprehensive description of the point.
- Importance Score: An integer score between 0-100 that indicates how important the point is in answering the user's question. An 'I don't know' type of response should have a score of 0.

The response shall preserve the original meaning and use of modal verbs such as "shall", "may" or "will".
Do not include information where the supporting evidence for it is not provided.

The response should be HTML formatted as follows:

<point><description>"Description of point 1..."</description><score>score_value</score></point>
<point><description>"Description of point 2..."</description><score>score_value</score></point>


"""
```

Now we have finished extracting the community content. Next, we pass this content to the LLM, and the LLM answers the user question based on this content.

```python
def global_query(self, query, level=1):
        context = self.build_global_query_context(query, level)
        prompt = GLOBAL_QUERY.format(query=query, context=context)
        response = self.llm.predict(prompt)
        return response

GLOBAL_QUERY = """
## User Query
{query}
## Context
{context}
## Task
Based on given context, please provide a response to the user query.
## Your Response
"""
```

Now we have finished the implementation of the global query algorithm.


### Final Words

Congratulations on finishing this article. You now fully understand how to implement a minimal GraphRAG system and the thinking behind it. But the GraphRAG algorithm still has many unsolved problems. For example, because communities exist, update and delete operations on the knowledge graph become especially complex. A fixed community structure also adapts poorly to diverse query types. Some researchers are already working to improve these problems. I hope you also keep thinking and keep improving as you learn.

Readers can run the help.ipynb file in the repository to try out the TinyGraphRAG system I implemented.


## Acknowledgements


While writing Tiny-Graphrag, we referred to the following projects. These excellent project implementations helped me understand the details of the GraphRAG algorithm. We thank them:

[GraphRAG](https://github.com/microsoft/graphrag)

[nano-graphrag](https://github.com/gusye1234/nano-graphrag)

Note that Tiny-Graphrag is a simplified version of a GraphRAG implementation, and it is not suitable for a production environment. If you need a more complete GraphRAG implementation, we suggest you use the projects above.
