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
    OrtGenAIText2TextPipeline(const std::filesystem::path& models_path) {
        ogaConfig = OgaConfig::Create(models_path.string().c_str());
        *ogaConfig.PushToGenerationConfig(&genConfig);
        ogaModel = OgaModel::Create(*ogaConfig);

        // Populate genConfig and device once mechanism to bubble up config info to user plumbed in
        generator = std::make_optional(OrtGenAIText2TextGenerator(ogaModel));
    };

    GenerationConfig get_generation_config() const override {
        *ogaConfig.PushToGenerationConfig(&genConfig);
        return genConfig;
    };

    void set_generation_config(const GenerationConfig& config) override {
        genConfig = config;
        *ogaConfig.PullFromGenerationConfig(config);
    };

    const std::vector<Device> get_supported_devices() const override {
        std::vector<Device> devices(3);
        devices[0].identifier = "CPU";
        devices[0].config["ep"] = "CPU";
        devices[1].identifier = "GPU";
        devices[1].config["ep"] = "cuda";
        devices[1].config["enable_cuda_graph"] = "0";
        devices[2].identifier = "NPU";
        devices[2].config["ep"] = "OpenVINO";
        devices[2].config["device_type"] = "NPU";
        return devices;
    }

    Device get_device() const override {
        return device;
    };

    void set_device(const Device& device) override {
        this->device = device;
        std::string provider;
        std::map<std::string, const char*> providerOptions;
        for (auto config: device.config) {
            if (config.first == "ep") {
                provider = std::any_cast<const char*>(config.second);
            }
            else {
                providerOptions[config.first] = std::any_cast<const char*>(config.second);
            }
        }
        if (provider == "follow_config") {
            return;
        }
        else {
            (*ogaConfig).ClearProviders();
            (*ogaConfig).AppendProvider(provider.c_str());
            for (auto option : providerOptions) {
                (*ogaConfig).SetProviderOption(provider.c_str(), option.first.c_str(), option.second);
            }
        }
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
                [](const std::filesystem::path& models_path) {
                    return std::make_shared<ort::genai::OrtGenAIText2TextPipeline>(models_path);
                }
            );
        }
    };
    static Registrar registrar;
}
