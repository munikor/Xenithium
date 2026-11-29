// Xenithium · where a LoRA adapter's targets land in the qwen35 runtime (arch/qwen35/lora_plan.hpp).
#include "xenithium/arch/qwen35/lora_plan.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

#include "xenithium/kernels/rows.hpp"

namespace xenithium::arch::qwen35 {

namespace {

constexpr int kTile = 16;  // the dense GEMM body's column tile

struct SlotName {
  std::string_view module;
  LoraSlot slot;
};
constexpr std::array<SlotName, 7> kSlots = {{{"self_attn.q_proj", LoraSlot::q},
                                             {"self_attn.k_proj", LoraSlot::k},
                                             {"self_attn.v_proj", LoraSlot::v},
                                             {"self_attn.o_proj", LoraSlot::o},
                                             {"mlp.gate_proj", LoraSlot::gate},
                                             {"mlp.up_proj", LoraSlot::up},
                                             {"mlp.down_proj", LoraSlot::down}}};

[[noreturn]] void fail(const model::TensorInfo &t, const std::string &what) { throw std::runtime_error("lora adapter: " + t.name + ": " + what); }

// The slot's base Linear and where its delta starts in a card's target row.
LoraPlacement place(const Config &cfg, LoraSlot slot, int cards) {
  const int q_n = cfg.q_heads * (cfg.attn_output_gate ? 2 : 1) * cfg.head_dim;  // query | gate of every head
  const int kv_n = cfg.kv_heads * cfg.head_dim;
  LoraPlacement p;
  p.slot = slot;
  switch (slot) {
    case LoraSlot::q: p.by_rows = true, p.in = cfg.hidden, p.out = q_n, p.out_off = 0; break;
    case LoraSlot::k: p.by_rows = true, p.in = cfg.hidden, p.out = kv_n, p.out_off = q_n / cards; break;
    case LoraSlot::v: p.by_rows = true, p.in = cfg.hidden, p.out = kv_n, p.out_off = (q_n + kv_n) / cards; break;
    case LoraSlot::o: p.by_rows = false, p.in = cfg.q_heads * cfg.head_dim, p.out = cfg.hidden, p.out_off = 0; break;
    case LoraSlot::gate: p.by_rows = true, p.in = cfg.hidden, p.out = cfg.inter, p.out_off = 0; break;
    case LoraSlot::up: p.by_rows = true, p.in = cfg.hidden, p.out = cfg.inter, p.out_off = cfg.inter / cards; break;
    case LoraSlot::down: p.by_rows = false, p.in = cfg.inter, p.out = cfg.hidden, p.out_off = 0; break;
  }
  p.k = p.by_rows ? p.in : p.in / cards;
  p.n = p.by_rows ? p.out / cards : p.out;
  return p;
}

bool attention_slot(LoraSlot s) { return s == LoraSlot::q || s == LoraSlot::k || s == LoraSlot::v || s == LoraSlot::o; }

}  // namespace

int LoraPlan::n_max() const {
  int n = 0;
  for (const LoraPlacement &p : at) n = std::max(n, p.n);
  return n;
}

size_t LoraPlan::weight_bytes() const {
  size_t bytes = 0;
  for (const LoraPlacement &p : at) bytes += (static_cast<size_t>(rank16) * p.k + static_cast<size_t>(p.n) * rank16) * 2;
  return bytes;
}

int LoraPlan::scratch_rows(int m_max) { return std::max(kernels::kMaxShape, m_max); }

size_t LoraPlan::scratch_bytes(int m_max) const {
  const size_t rows = static_cast<size_t>(scratch_rows(m_max));
  return rows * rank16 * (4 + 2) + rows * n_max() * 4;
}

LoraPlan lora_plan(const Config &cfg, const model::Adapter &adapter, int cards) {
  if (cards < 1) throw std::invalid_argument("lora_plan: cards >= 1");
  LoraPlan plan;
  plan.cards = cards;
  plan.rank = adapter.rank();
  plan.rank16 = (adapter.rank() + kTile - 1) / kTile * kTile;
  plan.scale = adapter.scale();
  for (const model::LoraTarget &t : adapter.targets()) {
    const auto name = std::find_if(kSlots.begin(), kSlots.end(), [&](const SlotName &s) { return s.module == t.module; });
    if (name == kSlots.end())
      fail(*t.a, "module " + t.module + " has no adapter path in this runtime (self_attn.{q,k,v,o}_proj and mlp.{gate,up,down}_proj do)");
    if (t.layer >= cfg.layers) fail(*t.a, "layer " + std::to_string(t.layer) + " is past the model's " + std::to_string(cfg.layers) + " layers");
    if (attention_slot(name->slot) && !cfg.full_attention[static_cast<size_t>(t.layer)])
      fail(*t.a, "layer " + std::to_string(t.layer) + " is not a full-attention layer (it has no " + t.module + ")");
    LoraPlacement p = place(cfg, name->slot, cards);
    p.layer = t.layer, p.a = t.a, p.b = t.b;
    if (t.a->dim(1) != p.in) fail(*t.a, "has " + std::to_string(t.a->dim(1)) + " input columns, the base " + t.module + " has " + std::to_string(p.in));
    if (t.b->dim(0) != p.out) fail(*t.b, "has " + std::to_string(t.b->dim(0)) + " output rows, the base " + t.module + " has " + std::to_string(p.out));
    if ((p.by_rows ? p.out : p.in) % cards || p.k % kTile || p.n % kTile)
      fail(*t.a, "its slice on " + std::to_string(cards) + " card(s) is not a whole number of 16-column tiles");
    plan.at.push_back(p);
  }
  // by layer, then slot: the order the loader packs and the order a layer applies them
  std::stable_sort(plan.at.begin(), plan.at.end(),
                   [](const LoraPlacement &x, const LoraPlacement &y) { return x.layer != y.layer ? x.layer < y.layer : x.slot < y.slot; });
  return plan;
}

}  // namespace xenithium::arch::qwen35
