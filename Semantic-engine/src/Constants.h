#pragma once

#include "SemanticEngine.h"

#include <cstddef>

namespace SematicEngine::Constants
{
	inline constexpr std::size_t c_MaxSequenceLength =
		SematicEngine::c_MaxSequenceLength;
	inline constexpr std::size_t c_EmbeddingDimensions =
		SematicEngine::c_EmbeddingDimensions;
	inline constexpr std::size_t c_SpecialTokenCount = 2;
	inline constexpr std::size_t c_MaxTokenCharacters = 100;
	inline constexpr std::size_t c_MaxBatchSize = 32;

	inline constexpr char c_ModelFilePath[] =
		"Semantic-engine/vendor/Model/all-MiniLM-L6-v2/model.onnx";
	inline constexpr char c_VocabularyFilePath[] =
		"Semantic-engine/vendor/Model/all-MiniLM-L6-v2/vocab.txt";
}
