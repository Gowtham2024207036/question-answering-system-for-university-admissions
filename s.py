import chromadb
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="workspace/embeddings")
collection.add(
    ids=["id1", "id2"],
    documents=[
        "This is a document about pineapple",
        "This is a document about oranges"
    ]
)

