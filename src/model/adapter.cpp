// Xenithium · a PEFT LoRA adapter directory, read on the host (model/adapter.hpp).
#include "xenithium/model/adapter.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "xenithium/kernels/pack.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::model {

namespace {

constexpr std::string_view kPeftRoot = "base_model.model.";
constexpr std::string_view kSuffixA = ".lora_A.weight", kSuffixB = ".lora_B.weight";

[[noreturn]] void fail(const std::string &what) { throw std::runtime_error("lora adapter: " + what); }

json::Value read_config(const std::string &dir) {
  const std::string path = dir + "/adapter_config.json";
  std::ifstream f(path);
  if (!f) fail("cannot open " + path);
  std::ostringstream text;
  text << f.rdbuf();
  json::Value cfg;
  std::string err;
  if (!json::parse(text.str(), cfg, &err) || !cfg.is_object()) fail("adapter_config.json: " + (err.empty() ? "not a JSON object" : err));
  return cfg;
}

// A config key that changes what the adapter computes must be off: a key this loader would otherwise ignore silently
// (and serve another model than the adapter's). Off = absent, null, false, "none", or an empty object / array.
void require_off(const json::Value &cfg, std::string_view key, std::string_view why) {
  const json::Value *v = cfg.get(key);
  if (!v || v->is_null()) return;
  const bool off = (v->is_bool() && !v->b) || (v->is_string() && (v->str.empty() || v->str == "none")) || (v->is_object() && v->obj.empty()) ||
                   (v->is_array() && v->arr.empty());
  if (!off) fail("adapter_config.json sets " + std::string(key) + " (" + std::string(why) + "), which is not supported");
}

int positive_int(const json::Value &cfg, std::string_view key) {
  const json::Value *v = cfg.get(key);
  if (!v || !v->is_number() || !v->is_int() || v->num < 1 || v->num > 4096) fail("adapter_config.json has no integer " + std::string(key) + " in 1..4096");
  return static_cast<int>(v->num);
}

// "<layers_prefix><layer>.<module><suffix>" behind PEFT's root -> (layer, module, is_a); false when the name is not of
// that form.
bool parse_name(std::string_view name, std::string_view layers_prefix, int &layer, std::string &module, bool &is_a) {
  if (name.substr(0, kPeftRoot.size()) != kPeftRoot) return false;
  name.remove_prefix(kPeftRoot.size());
  if (name.substr(0, layers_prefix.size()) != layers_prefix) return false;
  name.remove_prefix(layers_prefix.size());
  const size_t dot = name.find('.');
  if (dot == std::string_view::npos || dot == 0) return false;
  const auto [end, ec] = std::from_chars(name.data(), name.data() + dot, layer);
  if (ec != std::errc{} || end != name.data() + dot || layer < 0) return false;
  name.remove_prefix(dot + 1);
  for (const auto &[suffix, a] : {std::pair{kSuffixA, true}, std::pair{kSuffixB, false}})
    if (name.size() > suffix.size() && name.substr(name.size() - suffix.size()) == suffix) {
      module = std::string(name.substr(0, name.size() - suffix.size()));
      is_a = a;
      return true;
    }
  return false;
}

}  // namespace

Adapter Adapter::open(const std::string &dir, std::string_view layers_prefix) {
  const json::Value cfg = read_config(dir);
  if (const std::string *type = cfg.get_string("peft_type"); !type || *type != "LORA") fail("adapter_config.json: peft_type must be LORA");
  const int rank = positive_int(cfg, "r");
  const json::Value *alpha = cfg.get("lora_alpha");
  if (!alpha || !alpha->is_number() || !(alpha->num > 0)) fail("adapter_config.json has no positive lora_alpha");
  require_off(cfg, "use_dora", "a weight-decomposed adapter");
  require_off(cfg, "use_rslora", "the rank-stabilised scale");
  require_off(cfg, "bias", "trained bias terms");
  require_off(cfg, "lora_bias", "a bias on lora_B");
  require_off(cfg, "modules_to_save", "fully trained modules beside the low-rank ones");
  require_off(cfg, "rank_pattern", "a rank per module");
  require_off(cfg, "alpha_pattern", "a scale per module");
  require_off(cfg, "fan_in_fan_out", "transposed base weights");
  require_off(cfg, "layer_replication", "replicated layers");
  require_off(cfg, "trainable_token_indices", "trained token embeddings");

  // (no index cross-check: an adapter directory has no model.safetensors.index.json)
  Adapter ad(Checkpoint::open(dir, false));
  ad.name_ = std::filesystem::path(dir).lexically_normal().filename().string();
  if (ad.name_.empty()) ad.name_ = std::filesystem::path(dir).lexically_normal().parent_path().filename().string();  // "dir/"
  if (const std::string *base = cfg.get_string("base_model_name_or_path")) ad.base_model_ = *base;
  ad.rank_ = rank;
  ad.scale_ = static_cast<float>(alpha->num / rank);

  std::map<std::pair<int, std::string>, LoraTarget> found;  // ordered: by layer, then module
  for (const TensorInfo &t : ad.ck_.tensors()) {
    int layer = 0;
    std::string module;
    bool is_a = false;
    if (!parse_name(t.name, layers_prefix, layer, module, is_a))
      fail(t.name + " is not a lora_A / lora_B weight of a decoder layer (" + std::string(kPeftRoot) + std::string(layers_prefix) + "<layer>.<module>.lora_{A,B}.weight)");
    if (t.dtype != DType::f32) fail(t.name + " is " + t.dtype_str + ", the A / B matrices must be F32");
    if (t.shape.size() != 2 || t.dim(is_a ? 0 : 1) != rank)
      fail(t.name + " has shape [" + std::to_string(t.dim(0)) + ", " + std::to_string(t.dim(1)) + "], its rank dimension must be r = " + std::to_string(rank));
    LoraTarget &target = found[{layer, module}];
    target.layer = layer, target.module = module;
    (is_a ? target.a : target.b) = &t;
  }
  if (found.empty()) fail("no lora_A / lora_B tensors in " + dir);
  for (auto &[key, target] : found) {
    if (!target.a || !target.b)
      fail("layer " + std::to_string(target.layer) + " " + target.module + " has " + (target.a ? "a lora_A but no lora_B" : "a lora_B but no lora_A"));
    ad.targets_.push_back(std::move(target));
  }
  return ad;
}

std::vector<uint16_t> Adapter::read_bf16(const TensorInfo &t) const {
  const std::string &path = ck_.shards()[t.shard].path;
  std::vector<float> values(static_cast<size_t>(t.numel()));
  if (values.size() * sizeof(float) != t.bytes) fail(t.name + ": " + std::to_string(t.bytes) + " bytes are not its F32 elements");
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) fail("cannot open " + path);
  size_t done = 0;
  while (done < t.bytes) {
    const ssize_t got = ::pread(fd, reinterpret_cast<char *>(values.data()) + done, t.bytes - done, static_cast<off_t>(t.offset + done));
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) break;
    done += static_cast<size_t>(got);
  }
  ::close(fd);
  if (done != t.bytes) fail("short read of " + t.name);
  std::vector<uint16_t> bits(values.size());
  std::transform(values.begin(), values.end(), bits.begin(), [](float v) { return kernels::bf16_bits(v); });
  return bits;
}

}  // namespace xenithium::model
