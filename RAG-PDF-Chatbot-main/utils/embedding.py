def generate_embeddings(client, texts, batch_size=100):
    """Generate embedding vectors for a list of text chunks in batches."""
    if not texts:
        raise ValueError("Text list is empty")

    embeddings = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=batch,
        )
        embeddings.extend(embedding.values for embedding in response.embeddings)
    return embeddings


def generate_query_embedding(client,query):
    response = client.models.embed_content(
        model = 'gemini-embedding-001',
        contents = query
    )

    return response.embeddings[0].values