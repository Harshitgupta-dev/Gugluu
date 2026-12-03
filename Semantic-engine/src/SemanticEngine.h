#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#ifdef _WIN32
#ifdef SEMANTIC_ENGINE_BUILD
#define SEMANTIC_ENGINE_API __declspec(dllexport)
#else
#define SEMANTIC_ENGINE_API __declspec(dllimport)
#endif
#else
#define SEMANTIC_ENGINE_API __attribute__((visibility("default")))
#endif

namespace SematicEngine
{
	inline constexpr std::size_t c_MaxSequenceLength = 256;
	inline constexpr std::size_t c_EmbeddingDimensions = 384;

	struct TokenizedText
	{
		std::vector<std::int64_t> InputIds;
		std::vector<std::int64_t> AttentionMask;
	};

	struct SimilarityResult
	{
		std::size_t ChunkIndex;
		float Similarity;
	};

	SEMANTIC_ENGINE_API TokenizedText Tokenize(
		const std::string& a_InputString);

	SEMANTIC_ENGINE_API std::vector<float> CreateEmbeddings(
		const TokenizedText& a_Tokenized);

	SEMANTIC_ENGINE_API void InitializeSimilarityModel(
		const std::vector<float>& a_Embeddings);

	SEMANTIC_ENGINE_API std::vector<SimilarityResult> GetSimilarityMap(
		const std::vector<float>& a_QueryEmbedding,
		std::size_t a_TopK = 500);
}

namespace SemanticEngine = SematicEngine;
