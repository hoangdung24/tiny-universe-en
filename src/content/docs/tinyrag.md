---
title: "Tiny RAG: Build a Retrieval-Augmented Generation System from Scratch"
description: "Hand-build a minimal RAG pipeline in Python: embeddings, document loading and chunking, a vector store, retrieval, and the LLM answer module."
---

Live coding session on building RAG by hand: [Live link](https://meeting.tencent.com/v2/cloud-record/share?id=4306b90c-d772-4faa-baeb-1f4e0bf4569f&from=3&is-single=false&record_type=2)

Next, we will build a simple RAG model step by step. This model is a simplified version of RAG. We call it Tiny-RAG. Tiny-RAG keeps only the core functions of RAG: Retrieval and Generation. Tiny-RAG helps you understand the principles and the implementation of a RAG model.

Now we begin.

## 1. Introduction to RAG

An LLM produces misleading "hallucinations". Its knowledge may be out of date. It handles specific knowledge poorly. It lacks deep insight in professional domains, and its reasoning ability is limited.

Against this background, Retrieval-Augmented Generation (RAG) appeared. It became a major trend in the AI era.

Before the language model generates an answer, RAG first retrieves related information from a large document database. It then uses that information to guide the generation process. This greatly improves the accuracy and the relevance of the content. RAG reduces hallucinations. It speeds up knowledge updates. It improves the traceability of generated content. As a result, large language models become more practical and more trustworthy in real applications.

What are the basic parts of RAG?

- A vectorization module. It converts document fragments into vectors.
- A document loading and chunking module. It loads documents and splits them into fragments.
- A database. It stores the document fragments and their vector representations.
- A retrieval module. It retrieves related document fragments from a Query (question).
- A large model module. It answers the user's question from the retrieved documents.

These parts are all the module content of the TinyRAG repository.

<img src="/images/tinyrag/images/rag-learning-overview.webp" alt="Overview diagram of the RAG learning module" width="3805" height="1757" />

Next, let us review the RAG pipeline.

- **Indexing**: split the document library into short Chunks, and build a vector index with an encoder.
- **Retrieval**: retrieve related document fragments by the similarity between the question and the chunks.
- **Generation**: generate an answer to the question, conditioned on the retrieved context.

This is the pipeline in the figure below. The image source is ***[Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/pdf/2312.10997.pdf)***

<img src="/images/tinyrag/images/RAG.webp" alt="RAG pipeline: indexing, retrieval, and generation" width="1561" height="910" />

## 2. Vectorization

First, let us implement a vectorization class. It is the base of the RAG architecture. The vectorization class converts document fragments into vectors. It maps a piece of text to a vector.

First we set an `Embedding` base class. When we use other models, we only need to inherit this base class and modify it. This makes code extension easy.

```python
class BaseEmbeddings:
    """
    Base class for embeddings
    """
    def __init__(self, path: str, is_api: bool) -> None:
        self.path = path
        self.is_api = is_api
    
    def get_embedding(self, text: str, model: str) -> List[float]:
        raise NotImplementedError
    
    @classmethod
    def cosine_similarity(cls, vector1: List[float], vector2: List[float]) -> float:
        """
        calculate cosine similarity between two vectors
        """
        dot_product = np.dot(vector1, vector2)
        magnitude = np.linalg.norm(vector1) * np.linalg.norm(vector2)
        if not magnitude:
            return 0
        return dot_product / magnitude
```

Look at the methods of the `BaseEmbeddings` base class. First, there is a `get_embedding` method. This method gets the vector representation of text. Then there is a `cosine_similarity` method. This method calculates the cosine similarity between two vectors. The class init also sets the model path and whether the model is an API model. For example, if you use the OpenAI Embedding API, set `self.is_api=Ture`.

If you inherit the `BaseEmbeddings` class, you only need to write the `get_embedding` method. The `cosine_similarity` method is inherited and can be used directly. This is the benefit of a base class.

```python
class OpenAIEmbedding(BaseEmbeddings):
    """
    class for OpenAI embeddings
    """
    def __init__(self, path: str = '', is_api: bool = True) -> None:
        super().__init__(path, is_api)
        if self.is_api:
            from openai import OpenAI
            self.client = OpenAI()
            self.client.api_key = os.getenv("OPENAI_API_KEY")
            self.client.base_url = os.getenv("OPENAI_BASE_URL")
    
    def get_embedding(self, text: str, model: str = "text-embedding-3-large") -> List[float]:
        if self.is_api:
            text = text.replace("\n", " ")
            return self.client.embeddings.create(input=[text], model=model).data[0].embedding
        else:
            raise NotImplementedError
```

## 3. Document Loading and Chunking

Next, we implement a document loading and chunking class. This class loads documents and splits them into fragments.

Which documents do we split? A document can be an article, a book, a conversation, a piece of code, and so on. The document content can be anything, as long as it is text. For example: a pdf file, an md file, a txt file, and so on.

Only part of the content is shown here. The complete code is in the ***[RAG/utils.py](./RAG/utils.py)*** file. In this code you can see the supported file types: pdf, md, txt. You only need to write the corresponding function for each type.

```python
def read_file_content(cls, file_path: str):
    # Choose the read method by file extension
    if file_path.endswith('.pdf'):
        return cls.read_pdf(file_path)
    elif file_path.endswith('.md'):
        return cls.read_markdown(file_path)
    elif file_path.endswith('.txt'):
        return cls.read_text(file_path)
    else:
        raise ValueError("Unsupported file type")
```

After we read the file content, we still need to split it. How do we split? Next, we split the document by Token length. We can set a maximum Token length, and split the document by this maximum Token length. The resulting fragments then have roughly the same length.

During chunking, note that adjacent fragments should overlap. This overlap helps retrieval find the related document fragments. Also, split the document by sentence when possible. That is, do a rough split by `\n`. This keeps sentence content complete.

```python
def get_chunk(cls, text: str, max_token_len: int = 600, cover_content: int = 150):
    chunk_text = []

    curr_len = 0
    curr_chunk = ''

    lines = text.split('\n')  # Assume the text is split into lines by the newline character

    for line in lines:
        line = line.replace(' ', '')
        line_len = len(enc.encode(line))
        if line_len > max_token_len:
            print('warning line_len = ', line_len)
        if curr_len + line_len <= max_token_len:
            curr_chunk += line
            curr_chunk += '\n'
            curr_len += line_len
            curr_len += 1
        else:
            chunk_text.append(curr_chunk)
            curr_chunk = curr_chunk[-cover_content:]+line
            curr_len = line_len + cover_content

    if curr_chunk:
        chunk_text.append(curr_chunk)

    return chunk_text
```

## 4. Database && Vector Retrieval

Above, we did the document chunking and the Embedding model loading. Next, we design a vector database. It stores the document fragments and their vector representations.

We also design a retrieval module. It retrieves related document fragments from a Query (question). Now we push forward.

For a minimal RAG architecture, how many functions does a database need?

- `persist`: persist the database, save it locally
- `load_vector`: load the database from local storage
- `get_vector`: get the vector representation of the documents
- `query`: retrieve related document fragments from the question

These four modules are the functions that a minimal RAG database needs. The specific code is in the ***[RAG/VectorBase.py](./RAG/VectorBase.py)*** file.

```python
class VectorStore:
    def __init__(self, document: List[str] = ['']) -> None:
        self.document = document

    def get_vector(self, EmbeddingModel: BaseEmbeddings) -> List[List[float]]:
        # Get the vector representation of the documents
        pass

    def persist(self, path: str = 'storage'):
        # Persist the database, save it locally
        pass

    def load_vector(self, path: str = 'storage'):
        # Load the database from local storage
        pass

    def query(self, query: str, EmbeddingModel: BaseEmbeddings, k: int = 1) -> List[str]:
        # Retrieve related document fragments from the question
        pass
```

Now let us look at how the `query` method is implemented.

First, vectorize the question the user asks. Then retrieve related document fragments from the database. Finally, return the retrieved document fragments. You can see that the vector retrieval uses only `Numpy` for speed. The code is very easy to understand and to modify.

The main goal is easy rewriting and easy understanding. It does not use a mature database. This helps you understand the principles of RAG better.

```python
def query(self, query: str, EmbeddingModel: BaseEmbeddings, k: int = 1) -> List[str]:
    query_vector = EmbeddingModel.get_embedding(query)
    result = np.array([self.get_similarity(query_vector, vector)
                        for vector in self.vectors])
    return np.array(self.document)[result.argsort()[-k:][::-1]].tolist()
```


## 5. Large Model Module

Now we reach the last module: the large model module. This module answers the user's question from the retrieved documents.

As before, we first implement a base class. Then we can quickly extend it for any other model of interest.

```python
class BaseModel:
    def __init__(self, path: str = '') -> None:
        self.path = path

    def chat(self, prompt: str, history: List[dict], content: str) -> str:
        pass

    def load_model(self):
        pass
```

`BaseModel` contains two methods: `chat` and `load_model`. If you use an API model, such as OpenAI, you do not need the `load_model` method. If you run locally, you will choose an open source model, and then you need the `load_model` method.

Here we take the ***[InternLM2-chat-7B](https://huggingface.co/internlm/internlm2-chat-7b)*** model as an example. You can give the ***[InternLM](https://github.com/InternLM/InternLM)*** repository a star. Also give me a star.

```python
class InternLMChat(BaseModel):
    def __init__(self, path: str = '') -> None:
        super().__init__(path)
        self.load_model()

    def chat(self, prompt: str, history: List = [], content: str='') -> str:
        prompt = PROMPT_TEMPLATE['InternLM_PROMPT_TEMPALTE'].format(question=prompt, context=content)
        response, history = self.model.chat(self.tokenizer, prompt, history)
        return response


    def load_model(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(self.path, torch_dtype=torch.float16, trust_remote_code=True).cuda()
```

You can keep all prompts in a dictionary. This is easier to maintain.

```python
PROMPT_TEMPLATE = dict(
    InternLM_PROMPT_TEMPALTE="""First summarize the context, then use the context to answer the user's question. If you do not know the answer, say you do not know. Always answer in Chinese.
        Question: {question}
        Reference context:
        ···
        {context}
        ···
        If the given context does not let you answer, reply that the database has no such content and you do not know.
        Useful answer:"""
)
```

Now we can use the InternLM2 model to do RAG.

## 6.  LLM Tiny-RAG Demo

Next, let us look at the Tiny-RAG Demo.

```python
from RAG.VectorBase import VectorStore
from RAG.utils import ReadFiles
from RAG.LLM import OpenAIChat, InternLMChat
from RAG.Embeddings import JinaEmbedding, ZhipuEmbedding


# Database not saved
docs = ReadFiles('./data').get_content(max_token_len=600, cover_content=150) # Get all file content in the data directory and split it
vector = VectorStore(docs)
embedding = ZhipuEmbedding() # Create the EmbeddingModel
vector.get_vector(EmbeddingModel=embedding)
vector.persist(path='storage') # Save the vectors and the document content to the storage directory. Next time you can load the local database directly

question = 'What is the principle of git?'

content = vector.query(question, model='zhipu', k=1)[0]
chat = InternLMChat(path='model_path')
print(chat.chat(question, [], content))
```

Of course, we can also load an already prepared database from local storage. After all, we wrote this function in the database section above.

```python
from RAG.VectorBase import VectorStore
from RAG.utils import ReadFiles
from RAG.LLM import OpenAIChat, InternLMChat
from RAG.Embeddings import JinaEmbedding, ZhipuEmbedding

# After saving the database
vector = VectorStore()

vector.load_vector('./storage') # Load the local database

question = 'What is the principle of git?'

embedding = ZhipuEmbedding() # Create the EmbeddingModel

content = vector.query(question, EmbeddingModel=embedding, k=1)[0]
chat = InternLMChat(path='model_path')
print(chat.chat(question, [], content))
```

## 7. Summary

After the lesson above, did you learn how to build a minimal RAG architecture? You surely did.

Let us review again. What should a minimal RAG contain? Write it from memory.

- Vectorization module
- Document loading and chunking module
- Database
- Vector retrieval
- Large model module

You have learned it. Do not forget to give the project a star.

## 8. References

- [When Large Language Models Meet Vector Databases: A Survey](https://arxiv.org/abs/2402.01763)
- [Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997)
- [Learning to Filter Context for Retrieval-Augmented Generation](https://arxiv.org/abs/2311.08377)
- [In-Context Retrieval-Augmented Language Models](https://arxiv.org/abs/2302.00083)
