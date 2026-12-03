#pragma once

#include "ONNX.h"

namespace SematicEngine
{
std::vector<float> CreateEmbeddingsImpl(
	const TokenizedText& a_Tokenized);
}
