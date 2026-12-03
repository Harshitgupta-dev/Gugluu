#include "Semantic-engine/src/pch.h"
#include "SemanticEngine.h"
#include "Embedding/Embedding.h"
#include "SimilarityModel/FAISS.h"
#include "Tokenizer/Tokenizer.h"

namespace SematicEngine
{
	TokenizedText Tokenize(const std::string& a_InputString)
	{
		return Tokenizer::s_Tokenize(a_InputString);
	}

	std::vector<float> CreateEmbeddings(const TokenizedText& a_Tokenized)
	{
		return CreateEmbeddingsImpl(a_Tokenized);
	}

	void InitializeSimilarityModel(const std::vector<float>& a_Embeddings)
	{
		FAISS::s_Initialize(a_Embeddings);
	}

	std::vector<SimilarityResult> GetSimilarityMap(
		const std::vector<float>& a_QueryEmbedding,
		std::size_t a_TopK)
	{
		return FAISS::s_GetSimilarityMap(a_QueryEmbedding, a_TopK);
	}
}
