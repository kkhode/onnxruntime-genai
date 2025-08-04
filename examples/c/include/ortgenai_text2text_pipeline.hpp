// ORT GenAI mods using common headers
#include <string>

#include <ort_genai.h>
#include "pipelines\text2text_pipeline.hpp"
#include "pipelines\pipeline_factory.hpp"

using namespace onnx::genai;
using namespace onnx::genai::Text2Text;

namespace ort::genai {

class OrtGenAIText2TextGenerator : public Generator {
public:
    OrtGenAIText2TextGenerator(const std::unique_ptr<OgaModel>& model) {
        tokenizer = OgaTokenizer::Create(*model);
        tokenizerStream = OgaTokenizerStream::Create(*tokenizer);
        generator = OgaGenerator::Create(*model, *OgaGeneratorParams::Create(*model));
    }

    void AppendInputTokens(const std::string& tokens) override {
        const std::string prompt = "<|user|>\n" + tokens + "<|end|>\n<|assistant|>";
        auto sequences = OgaSequences::Create();
        tokenizer->Encode(prompt.c_str(), *sequences);
        generator->AppendTokenSequences(*sequences);
    }

    std::string GenerateNextToken() const override {
        generator->GenerateNextToken();
        return tokenizerStream->Decode(generator->GetSequenceData(0)[generator->GetSequenceCount(0) - 1]);
    };

    bool IsDone() const override {
        return generator->IsDone();
    };

private:
    std::unique_ptr<OgaTokenizer> tokenizer;
    std::unique_ptr<OgaTokenizerStream> tokenizerStream;
    std::unique_ptr<OgaGenerator> generator;
};

class OrtGenAIText2TextPipeline : public Pipeline {
public:
    OrtGenAIText2TextPipeline(const std::filesystem::path& models_path, const std::vector<Device> devices) {
        ogaConfig = OgaConfig::Create(models_path.string().c_str());
        (*ogaConfig).PushToGenerationConfig(&genConfig);
        
        (*ogaConfig).ClearProviders();
        for (auto device : devices) {
            if (device.identifier == "CPU") {
                continue;
            }
            std::string provider;
            std::map<std::string, const char*> providerOptions;
            for (auto config : device.config) {
                if (config.first == "ep") {
                    provider = std::any_cast<const char*>(config.second);
                }
                else {
                    providerOptions[config.first] = std::any_cast<const char*>(config.second);
                }
            }
            (*ogaConfig).AppendProvider(provider.c_str());
            for (auto option : providerOptions) {
                (*ogaConfig).SetProviderOption(provider.c_str(), option.first.c_str(), option.second);
            }
        }

        ogaModel = OgaModel::Create(*ogaConfig);

        // Populate genConfig and device once mechanism to bubble up config info to user plumbed in
        generator = std::make_optional(OrtGenAIText2TextGenerator(ogaModel));
    };

    GenerationConfig get_generation_config() const override {
        return genConfig;
    };

    void set_generation_config(const GenerationConfig& config) override {
        (*ogaConfig).PullFromGenerationConfig(config);
        genConfig = config;
    };

    GenerationResult operator()(const GenerationInput& input) override {
        GenerationResult result;

        (*generator).AppendInputTokens(input.text);
        try {
            while (!(*generator).IsDone()) {
                result.text += (*generator).GenerateNextToken();
            }
        }
        catch (const std::exception& e) {
            std::cout << "Session Terminated: " << e.what() << std::endl;
        }

        return result;
    };


private:
    GenerationConfig genConfig;
    Device device;
    std::optional<OrtGenAIText2TextGenerator> generator;

    std::unique_ptr<OgaConfig> ogaConfig;
    std::unique_ptr<OgaModel> ogaModel;
};

}  // namespace ort::genai

namespace {
    struct Registrar {
        Registrar() {
            PipelineFactory::GetInstance().Register(
                "onnxruntime_genai",
                [](const std::filesystem::path& models_path, const std::vector<onnx::genai::Device> devices) {
                    return std::make_shared<ort::genai::OrtGenAIText2TextPipeline>(models_path, devices);
                }
            );

            DeviceFactory::GetInstance().Register(
                "onnxruntime_genai",
                []() {
                    std::vector<Device> devices(2);
                    devices[0].identifier = "CPU";
                    devices[1].identifier = "NPU";
                    devices[1].config["ep"] = "OpenVINO";
                    devices[1].config["device_type"] = "NPU";
                    devices[2].identifier = "GPU";
                    devices[2].config["ep"] = "cuda";
                    devices[2].config["enable_cuda_graph"] = "0";
                  return devices;
                }
            );
        }
    };
    static Registrar registrar;
}
