#pragma once

#include "SemanticEngine.h"

#include <onnxruntime_cxx_api.h>
#include <vector>

namespace SematicEngine
{
class ONNX
{
public:
	static std::vector<float> s_RunModel(const TokenizedText& a_TokenizedText);

private:
	ONNX();
	std::vector<float> RunModelImpl(const TokenizedText& a_TokenizedText);

	Ort::Env m_Environment;
	Ort::SessionOptions m_SessionOptions;
	Ort::Session m_Session;
	Ort::MemoryInfo m_MemoryInfo;
};
}
